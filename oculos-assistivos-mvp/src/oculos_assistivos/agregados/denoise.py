"""Supressão de ruído e foco na voz do usuário (100% local).

A cadeia processa o áudio do microfone antes do VAD e do faster-whisper:

1. filtro passa-faixa da voz (80 Hz a ~7,6 kHz), removendo rumble, vento,
   zumbido de rede e chiado de alta frequência, para os backends espectrais
   (o RNNoise é uma rede treinada para fala e processa o sinal direto, sem
   esse pré-filtro, preservando melhor as consoantes);
2. redução espectral com escolha automática de backend:
   DeepFilterNet (`df`, se instalado) -> RNNoise (`pyrnnoise`) ->
   noisereduce -> queda espectral interna (SciPy);
3. realce conservador de nível (AGC limitado a +/- ~10 dB) apenas quando há
   quadros de fala acima do piso de ruído, para o Whisper receber a voz em
   volume consistente sem estourar.

Nada sai do computador. Se um backend falhar, o próximo é tentado; se todos
falharem ou a biblioteca não estiver disponível, o áudio original é devolvido
sem alteração (passthrough seguro).
"""

from __future__ import annotations

import importlib.util
import threading
from dataclasses import dataclass

import numpy as np

_PRIORIDADE_BACKENDS = ("deepfilternet", "rnnoise", "noisereduce", "espectral")
_MODULOS_BACKEND = {
    "deepfilternet": "df",
    "rnnoise": "pyrnnoise",
    "noisereduce": "noisereduce",
    "espectral": "scipy",
}


@dataclass(frozen=True)
class ResultadoDenoise:
    audio: bytes
    aplicado: bool
    disponivel: bool
    erro: str | None = None
    backend: str = "nenhum"
    ganho_db: float = 0.0


def _spec(nome: str) -> bool:
    try:
        return importlib.util.find_spec(nome) is not None
    except (ImportError, ValueError):
        return False


def backend_denoise() -> str:
    """Melhor backend de redução de ruído disponível no ambiente."""
    for nome in _PRIORIDADE_BACKENDS:
        if _spec(_MODULOS_BACKEND[nome]):
            return nome
    return "nenhum"


def _backend_disponivel(nome: str) -> bool:
    modulo = _MODULOS_BACKEND.get(nome)
    return bool(modulo) and _spec(modulo)


def _pcm16_para_float32(pcm: bytes) -> np.ndarray:
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    if len(pcm) % 2:
        pcm = pcm[:-1]
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def _float32_para_pcm16(amostras: np.ndarray) -> bytes:
    return (np.clip(amostras, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _ajustar_tamanho(amostras: np.ndarray, tamanho: int) -> np.ndarray:
    """Garante o mesmo número de amostras da entrada (resamplers divergem)."""
    y = np.asarray(amostras, dtype=np.float32).reshape(-1)
    if y.size >= tamanho:
        return y[:tamanho]
    if y.size == 0:
        return np.zeros(tamanho, dtype=np.float32)
    return np.pad(y, (0, tamanho - y.size)).astype(np.float32)


def _filtrar_voz(amostras: np.ndarray, sample_rate: int) -> np.ndarray:
    """Filtro passa-faixa 80 Hz..7,6 kHz (banda da voz) com zero-phase."""
    if amostras.size < 64:
        return amostras.copy()
    try:
        from scipy import signal

        nyquist = sample_rate / 2.0
        baixo = min(80.0, nyquist * 0.2)
        alto = min(7600.0, nyquist * 0.95)
        if alto <= baixo * 2:
            return amostras.copy()
        sos = signal.butter(
            4, [baixo, alto], btype="bandpass", fs=sample_rate, output="sos"
        )
        if amostras.size > 3 * len(sos) + 15:
            filtrado = signal.sosfiltfilt(sos, amostras)
        else:
            filtrado = signal.sosfilt(sos, amostras)
        return np.asarray(filtrado, dtype=np.float32)
    except Exception:
        return amostras.copy()


def _processar_rnnoise(amostras: np.ndarray, sample_rate: int) -> np.ndarray:
    """RNNoise (rede treinada para fala) via pyrnnoise; devolve float32."""
    from pyrnnoise import RNNoise  # type: ignore

    # Arredonda (em vez de truncar) ao voltar para int16: o truncamento
    # introduzia um viés negativo que fazia o RNNoise cortar o início de
    # palavras curtas ("Qual a cor..." virava "Olha a cor...").
    pcm16 = np.clip(
        np.rint(np.asarray(amostras, dtype=np.float32) * 32768.0),
        -32768,
        32767,
    ).astype(np.int16)
    rede = RNNoise(sample_rate=int(sample_rate))
    partes: list[np.ndarray] = []
    for _prob, quadro in rede.denoise_chunk(pcm16.reshape(1, -1), partial=True):
        partes.append(np.asarray(quadro).reshape(-1))
    if not partes:
        raise RuntimeError("RNNoise não devolveu áudio")
    saida = np.concatenate(partes).astype(np.float32) / 32768.0
    return _ajustar_tamanho(saida, amostras.size)


def _processar_noisereduce(amostras: np.ndarray, sample_rate: int) -> np.ndarray:
    """Spectral gating não estacionário do noisereduce."""
    import noisereduce as nr  # type: ignore

    saida = nr.reduce_noise(
        y=np.ascontiguousarray(amostras, dtype=np.float32),
        sr=int(sample_rate),
        stationary=False,
        prop_decrease=0.85,
        time_constant_s=1.2,
        time_mask_smooth_ms=64,
        freq_mask_smooth_hz=450,
        n_jobs=1,
        use_tqdm=False,
    )
    return _ajustar_tamanho(np.asarray(saida, dtype=np.float32), amostras.size)


def _processar_espectral(amostras: np.ndarray, sample_rate: int) -> np.ndarray:
    """Queda espectral interna (SciPy): perfil de ruído pelo percentil 15."""
    from scipy import signal

    n_fft = 512
    hop = 128
    _, _, espectro = signal.stft(
        amostras,
        fs=sample_rate,
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary="zeros",
        padded=True,
    )
    magnitude = np.abs(espectro)
    perfil = np.percentile(magnitude, 15, axis=1)
    perfil = signal.convolve(perfil, np.ones(5) / 5.0, mode="same")[:, None]
    limiar = perfil * 1.5
    ganho = np.clip((magnitude - limiar) / np.maximum(magnitude, 1e-9), 0.12, 1.0)
    ganho = signal.convolve(ganho, np.ones((1, 5)) / 5.0, mode="same")
    _, saida = signal.istft(
        espectro * ganho,
        fs=sample_rate,
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary=True,
    )
    return _ajustar_tamanho(np.asarray(saida, dtype=np.float32), amostras.size)


def _realcar_voz(amostras: np.ndarray, sample_rate: int) -> tuple[np.ndarray, float]:
    """AGC conservador: mede só quadros de fala e evita estourar o pico."""
    x = np.asarray(amostras, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x, 0.0
    pico = float(np.max(np.abs(x)))
    if pico < 1e-4:
        return x, 0.0

    quadro = max(1, int(0.02 * sample_rate))
    if x.size >= quadro * 2:
        n_quadros = x.size // quadro
        blocos = x[: n_quadros * quadro].reshape(n_quadros, quadro)
        rms_quadros = np.sqrt(np.mean(blocos * blocos, axis=1))
        piso = float(np.percentile(rms_quadros, 20))
        ativos = rms_quadros[rms_quadros > max(piso * 2.0, 0.002)]
        if ativos.size < 2:
            return x, 0.0
        rms_voz = float(np.sqrt(np.mean(ativos * ativos)))
    else:
        rms_voz = float(np.sqrt(np.mean(x * x)))
        if rms_voz < 0.003:
            return x, 0.0

    if rms_voz < 0.003:
        return x, 0.0
    ganho = float(np.clip(0.08 / rms_voz, 0.5, 3.0))
    if ganho > 1.0:
        # Não amplifica além do que cabe no pico sem clipar.
        ganho = min(ganho, 0.98 / max(pico, 1e-9))
    if abs(ganho - 1.0) < 0.02:
        return x, 0.0
    y = np.clip(x * ganho, -0.98, 0.98).astype(np.float32)
    return y, round(float(20.0 * np.log10(max(ganho, 1e-6))), 2)


class StreamDenoiseRnnoise:
    """Sessão de RNNoise em streaming para o microfone do guia.

    Recebe os chunks PCM16 conforme chegam e já processa os anteriores,
    mantendo só o último chunk pendente. No commit (``finalizar``) o último
    chunk fecha o frame do RNNoise com ``partial=True``, reproduzindo o
    processamento em lote sem pagar todo o custo de RNNoise depois do silêncio.
    """

    def __init__(self, sample_rate: int = 16000) -> None:
        from pyrnnoise import RNNoise  # type: ignore

        self.sample_rate = int(sample_rate)
        self.backend = "rnnoise"
        self._rede = RNNoise(sample_rate=self.sample_rate)
        self._pendente: np.ndarray | None = None
        self._partes: list[np.ndarray] = []
        self._total_amostras = 0
        self._soma_quadrados = 0.0
        self._original = bytearray()
        self._finalizado = False
        self._lock = threading.Lock()

    def alimentar(self, pcm: bytes) -> None:
        if self._finalizado or not pcm:
            return
        with self._lock:
            if len(pcm) % 2:
                pcm = pcm[:-1]
            if not pcm:
                return
            self._original.extend(pcm)
            amostras = _pcm16_para_float32(pcm)
            self._total_amostras += amostras.size
            self._soma_quadrados += float(np.dot(amostras, amostras))
            bloco = np.frombuffer(pcm, dtype="<i2").astype(np.int16)
            if self._pendente is not None:
                self._processar(self._pendente, partial=False)
            self._pendente = bloco

    def _processar(self, bloco: np.ndarray, *, partial: bool) -> None:
        if bloco.size == 0:
            return
        for _prob, quadro in self._rede.denoise_chunk(
            bloco.reshape(1, -1), partial=partial
        ):
            arr = np.asarray(quadro).reshape(-1)
            if arr.size:
                self._partes.append(arr.astype(np.int16, copy=False))

    def finalizar(self) -> ResultadoDenoise:
        with self._lock:
            if self._finalizado:
                raise RuntimeError("Sessão de denoise já finalizada")
            self._finalizado = True
            try:
                original = bytes(self._original)
                rms2 = self._soma_quadrados / max(1, self._total_amostras)
                if self._total_amostras <= 0 or rms2 < 1e-10:
                    return ResultadoDenoise(
                        audio=original,
                        aplicado=False,
                        disponivel=True,
                        backend="rnnoise",
                    )
                if self._pendente is not None:
                    self._processar(self._pendente, partial=True)
                    self._pendente = None
                if not self._partes:
                    raise RuntimeError("RNNoise não devolveu áudio")
                saida = (
                    np.concatenate(self._partes).astype(np.float32) / 32768.0
                )
                saida = _ajustar_tamanho(saida, self._total_amostras)
                saida, ganho_db = _realcar_voz(saida, self.sample_rate)
                saida = _ajustar_tamanho(saida, self._total_amostras)
                return ResultadoDenoise(
                    audio=_float32_para_pcm16(saida),
                    aplicado=True,
                    disponivel=True,
                    erro=None,
                    backend="rnnoise",
                    ganho_db=ganho_db,
                )
            finally:
                self._partes = []
                self._pendente = None


class SupressorRuido:
    """Supressão de ruído + foco na voz, com backend automático e fallback."""

    def __init__(self, *, backend: str = "auto") -> None:
        self._backend_pedido = (backend or "auto").strip().lower()
        self._df_model = None
        self._df_state = None
        self._df_lock = threading.Lock()
        self._falhas: set[str] = set()
        self._erro: str | None = None

    def _candidatos(self) -> list[str]:
        if self._backend_pedido != "auto":
            if (
                self._backend_pedido in _MODULOS_BACKEND
                and self._backend_pedido not in self._falhas
                and _backend_disponivel(self._backend_pedido)
            ):
                return [self._backend_pedido]
            return []
        return [
            nome
            for nome in _PRIORIDADE_BACKENDS
            if nome not in self._falhas and _backend_disponivel(nome)
        ]

    @property
    def backend(self) -> str:
        candidatos = self._candidatos()
        return candidatos[0] if candidatos else "nenhum"

    @property
    def disponivel(self) -> bool:
        return bool(self._candidatos())

    @property
    def erro(self) -> str | None:
        return self._erro

    def abrir_stream(self, sample_rate: int = 16000) -> StreamDenoiseRnnoise | None:
        """Abre sessão de RNNoise em streaming (None se o backend não suporta)."""
        if not self.disponivel or self.backend != "rnnoise":
            return None
        try:
            return StreamDenoiseRnnoise(sample_rate=sample_rate)
        except Exception as exc:
            self._falhas.add("rnnoise")
            self._erro = f"rnnoise stream: {type(exc).__name__}: {exc}"
            return None

    def _carregar_deepfilternet(self) -> None:
        if self._df_model is not None:
            return
        with self._df_lock:
            if self._df_model is not None:
                return
            from df.enhance import init_df  # type: ignore

            self._df_model, self._df_state, _ = init_df()

    def _processar_deepfilternet(
        self, amostras: np.ndarray, sample_rate: int
    ) -> np.ndarray:
        import torch
        import torchaudio
        from df.enhance import enhance  # type: ignore

        self._carregar_deepfilternet()
        tensor = torch.from_numpy(
            np.ascontiguousarray(amostras, dtype=np.float32)
        ).reshape(1, -1)
        if sample_rate != 48000:
            tensor = torchaudio.functional.resample(tensor, sample_rate, 48000)
        limpo = enhance(
            self._df_model, self._df_state, tensor, atten_lim_db=12.0
        )
        if sample_rate != 48000:
            limpo = torchaudio.functional.resample(limpo, 48000, sample_rate)
        saida = limpo.detach().cpu().numpy().reshape(-1).astype(np.float32)
        return _ajustar_tamanho(saida, amostras.size)

    def _aplicar_backend(
        self, nome: str, amostras: np.ndarray, sample_rate: int
    ) -> np.ndarray:
        if nome == "deepfilternet":
            return self._processar_deepfilternet(amostras, sample_rate)
        if nome == "rnnoise":
            return _processar_rnnoise(amostras, sample_rate)
        if nome == "noisereduce":
            return _processar_noisereduce(amostras, sample_rate)
        if nome == "espectral":
            return _processar_espectral(amostras, sample_rate)
        raise RuntimeError(f"backend desconhecido: {nome}")

    def processar(self, pcm: bytes, sample_rate: int = 16000) -> ResultadoDenoise:
        """Limpa o áudio do microfone para destacar a voz do usuário."""
        if not self.disponivel:
            return ResultadoDenoise(
                audio=pcm,
                aplicado=False,
                disponivel=False,
                erro="nenhum backend de supressão de ruído disponível",
                backend="nenhum",
            )
        if not pcm:
            return ResultadoDenoise(
                audio=pcm, aplicado=False, disponivel=True,
                backend=self.backend,
            )

        amostras = _pcm16_para_float32(pcm)
        tamanho = amostras.size
        if tamanho == 0:
            return ResultadoDenoise(
                audio=pcm, aplicado=False, disponivel=True,
                backend=self.backend,
            )
        rms = float(np.sqrt(np.mean(amostras * amostras)))
        if rms < 1e-5:
            return ResultadoDenoise(
                audio=pcm, aplicado=False, disponivel=True,
                backend=self.backend,
            )

        filtrado: np.ndarray | None = None
        erros: list[str] = []
        for nome in self._candidatos():
            try:
                if nome == "rnnoise":
                    entrada = amostras
                else:
                    if filtrado is None:
                        filtrado = _filtrar_voz(amostras, sample_rate)
                    entrada = filtrado
                limpo = self._aplicar_backend(nome, entrada, sample_rate)
                limpo = _ajustar_tamanho(limpo, tamanho)
                saida, ganho_db = _realcar_voz(limpo, sample_rate)
                saida = _ajustar_tamanho(saida, tamanho)
                self._erro = None
                return ResultadoDenoise(
                    audio=_float32_para_pcm16(saida),
                    aplicado=True,
                    disponivel=True,
                    erro=None,
                    backend=nome,
                    ganho_db=ganho_db,
                )
            except Exception as exc:
                self._falhas.add(nome)
                erros.append(f"{nome}: {type(exc).__name__}: {exc}")

        self._erro = "; ".join(erros) or "nenhum backend disponível"
        return ResultadoDenoise(
            audio=pcm,
            aplicado=False,
            disponivel=self.disponivel,
            erro=self._erro,
            backend="nenhum",
        )
