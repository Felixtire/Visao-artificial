"""Testes dos módulos agregados de visão/áudio (P0, P1 e P2).

Os testes usam fakes para as bibliotecas pesadas; o núcleo de cada módulo é
verificado sem baixar modelos nem depender de GPU.
"""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from oculos_assistivos.agregados import (
    ClassificadorEventosSonoros,
    DetectorKWS,
    DetectorPalavraAtivacao,
    DetectorVAD,
    LeitorOCR,
    QualidadeImagem,
    RastreadorBoxMOT,
    SintetizadorKokoro,
    SupressorRuido,
    SuavizadorDeteccoes,
    VerificadorLocutor,
    VerificadorVisual,
    avaliar_qualidade,
    backend_denoise,
    descrever_eventos_pt,
    descrever_qualidade_pt,
    detectar_fatiado,
    mapear_evento,
    para_pcm16,
    recortar_regiao,
    status_agregados,
    texto_para_fala,
)
from oculos_assistivos.agregados.ocr import LinhaOCR, ResultadoOCR
from oculos_assistivos.agregados.sahi_sliced import DeteccaoFatiada, _nms
from oculos_assistivos.spatial import Detection


# ---------------------------------------------------------------- qualidade
def _quadro_nitido() -> np.ndarray:
    xadrez = np.indices((480, 640)).sum(axis=0) % 2
    cinza = (xadrez * 255).astype(np.uint8)
    return cv2.cvtColor(cinza, cv2.COLOR_GRAY2BGR)


def test_qualidade_aceita_quadro_nitido():
    q = avaliar_qualidade(_quadro_nitido())
    assert q.ok is True
    assert q.motivo is None
    assert q.nitidez >= 45.0
    assert 35.0 <= q.brilho <= 225.0
    assert "nítida" in descrever_qualidade_pt(q)


def test_qualidade_rejeita_escuro_desfocado_e_estourado():
    escuro = np.zeros((480, 640, 3), dtype=np.uint8)
    q_escuro = avaliar_qualidade(escuro)
    assert q_escuro.ok is False and q_escuro.motivo == "escuro"

    borrado = cv2.GaussianBlur(_quadro_nitido(), (31, 31), 12)
    q_borrado = avaliar_qualidade(borrado)
    assert q_borrado.ok is False
    assert q_borrado.motivo in ("desfocado", "baixo_contraste")
    assert "Não descreva detalhes finos" in descrever_qualidade_pt(q_borrado)

    claro = np.full((480, 640, 3), 255, dtype=np.uint8)
    assert avaliar_qualidade(claro).motivo == "claro_demais"


def test_qualidade_sem_imagem():
    q = avaliar_qualidade(None)
    assert q.ok is False and q.motivo == "sem_imagem"


# ---------------------------------------------------------------- OCR
class _FakeOCRClassico:
    def __call__(self, frame):
        return (
            [
                [[[10, 200], [100, 200], [100, 230], [10, 230]], "RUA A", "0.88"],
                [[[10, 100], [200, 100], [200, 150], [10, 150]], "SAIDA 12", 0.92],
                [[[10, 300], [100, 300], [100, 330], [10, 330]], "ruido", 0.20],
            ],
            [0.1, 0.2, 0.3],
        )


class _FakeOCRNovo:
    def __call__(self, frame):
        return SimpleNamespace(
            txts=("PORTA 3", "SAIDA 12"),
            scores=(0.91, 0.87),
            boxes=(
                [[[10, 300], [200, 300], [200, 340], [10, 340]]],
                [[[10, 100], [200, 100], [200, 150], [10, 150]]],
            ),
        )


def test_ocr_formato_classico_filtra_duplicata_e_ordena():
    leitor = LeitorOCR(engine=_FakeOCRClassico())
    res = leitor.ler(np.zeros((480, 640, 3), dtype=np.uint8), conf_min=0.5)
    assert res.disponivel is True
    assert [l.texto for l in res.linhas] == ["SAIDA 12", "RUA A"]
    assert res.texto == "SAIDA 12 | RUA A"
    assert "SAIDA 12" in texto_para_fala(res)


def test_ocr_formato_novo_com_txts():
    leitor = LeitorOCR(engine=_FakeOCRNovo())
    res = leitor.ler(np.zeros((480, 640, 3), dtype=np.uint8))
    assert [l.texto for l in res.linhas] == ["SAIDA 12", "PORTA 3"]
    assert res.linhas[0].caixa == (10.0, 100.0, 200.0, 150.0)


def test_ocr_indisponivel_nao_lanca(monkeypatch):
    from oculos_assistivos.agregados import ocr as ocr_mod

    monkeypatch.setattr(ocr_mod, "_modulo_ocr", lambda: None)
    leitor = LeitorOCR()
    assert leitor.disponivel is False
    res = leitor.ler(np.zeros((10, 10, 3), dtype=np.uint8))
    assert res.disponivel is False and res.linhas == ()
    assert "não instalado" in (res.erro or "")


def test_texto_para_fala_vazio():
    vazio = ResultadoOCR((), True, None)
    assert texto_para_fala(vazio) == "Não encontrei texto legível na imagem."
    res = ResultadoOCR((LinhaOCR("RUA A", 0.9),), True, None)
    assert texto_para_fala(res) == "Texto lido: RUA A."


# ---------------------------------------------------------------- VAD
def test_vad_silero_usa_probabilidade(monkeypatch):
    monkeypatch.setattr(DetectorVAD, "disponivel", property(lambda self: True))
    det = DetectorVAD(limiar=0.5)
    det._model = object()
    det._torch = object()
    det._metodo = "silero"
    monkeypatch.setattr(det, "_carregar_silero", lambda: None)
    monkeypatch.setattr(det, "_prob_silero", lambda amostras: 0.8)
    res = det.avaliar(np.full(16000, 0.1, dtype=np.float32))
    assert res.fala is True and res.probabilidade == 0.8
    assert res.metodo == "silero" and res.disponivel is True

    monkeypatch.setattr(det, "_prob_silero", lambda amostras: 0.01)
    res = det.avaliar(np.zeros(16000, dtype=np.float32))
    assert res.fala is False


def test_vad_fallback_energia(monkeypatch):
    monkeypatch.setattr(DetectorVAD, "disponivel", property(lambda self: False))
    det = DetectorVAD(limiar=0.5, energia_min=0.008)
    silencio = det.avaliar(np.zeros(16000, dtype=np.float32))
    assert silencio.fala is False and silencio.metodo == "energia"

    t = np.linspace(0, 1, 16000, dtype=np.float32)
    fala = det.avaliar(0.2 * np.sin(2 * np.pi * 440 * t))
    assert fala.fala is True and fala.probabilidade >= 0.9

    baixo = det.avaliar(np.full(16000, 0.002, dtype=np.float32))
    assert baixo.fala is False


def test_vad_aceita_pcm16_bytes(monkeypatch):
    monkeypatch.setattr(DetectorVAD, "disponivel", property(lambda self: False))
    det = DetectorVAD()
    pcm = (np.full(16000, 0.2, dtype=np.float32) * 32767).astype("<i2").tobytes()
    assert det.avaliar(pcm).fala is True
    assert det.avaliar(b"").fala is False


# ---------------------------------------------------------------- denoise
def _audio_fala_com_ruido():
    sr = 16000
    rng = np.random.default_rng(0)
    t = np.arange(int(sr * 2.4)) / sr
    f0 = 130 + 10 * np.sin(2 * np.pi * 3 * t)
    fase = 2 * np.pi * np.cumsum(f0) / sr
    voz = sum((1.0 / k) * np.sin(k * fase) for k in range(1, 10))
    envelope = np.clip(np.sin(2 * np.pi * 3 * t) ** 2, 0, 1)
    ativo = ((t > 0.5) & (t < 1.2)) | ((t > 1.5) & (t < 2.1))
    voz = voz * envelope * ativo
    voz = voz / np.max(np.abs(voz))
    ruido = (
        0.25 * rng.standard_normal(len(t))
        + 0.15 * np.sin(2 * np.pi * 60 * t)
        + 0.20 * np.sin(2 * np.pi * 25 * t)
    )
    mistura = np.clip(voz * 0.7 + ruido * 0.5, -1.0, 1.0)
    return (mistura * 32767).astype("<i2").tobytes(), mistura, ativo


def _rms(amostras: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(amostras))))


def test_denoise_ativo_por_padrao_config(monkeypatch):
    from oculos_assistivos.agregados import config as cfg

    monkeypatch.delenv("OCULOS_DENOISE", raising=False)
    assert cfg.denoise_ativo() is True
    monkeypatch.setenv("OCULOS_DENOISE", "0")
    assert cfg.denoise_ativo() is False


def test_denoise_sem_biblioteca_devolve_original(monkeypatch):
    monkeypatch.setattr(SupressorRuido, "disponivel", property(lambda self: False))
    sup = SupressorRuido()
    pcm = b"\x01\x02\x03\x04"
    res = sup.processar(pcm)
    assert res.audio == pcm and res.aplicado is False and res.disponivel is False
    assert res.backend == "nenhum"


def test_denoise_auto_reduz_ruido_e_preserva_fala():
    if backend_denoise() == "nenhum":
        pytest.skip("nenhum backend de supressão de ruído instalado")
    pcm, mistura, ativo = _audio_fala_com_ruido()
    sup = SupressorRuido()
    res = sup.processar(pcm, 16000)
    assert res.disponivel is True and res.aplicado is True and res.erro is None
    assert res.backend in (
        "deepfilternet", "rnnoise", "noisereduce", "espectral",
    )
    assert len(res.audio) == len(pcm)
    saida = np.frombuffer(res.audio, dtype="<i2").astype(np.float32) / 32768.0
    assert saida.size == mistura.size
    assert _rms(saida[ativo]) > 0.02
    assert float(np.max(np.abs(saida))) <= 0.99

    snr_antes = _rms(mistura[ativo]) / max(_rms(mistura[~ativo]), 1e-9)
    snr_depois = _rms(saida[ativo]) / max(_rms(saida[~ativo]), 1e-9)
    assert snr_depois > snr_antes * 1.3
    if res.backend in ("rnnoise", "espectral", "deepfilternet"):
        assert snr_depois > snr_antes * 2.0


def test_denoise_espectral_fallback_interno_reduz_ruido():
    pytest.importorskip("scipy")
    pcm, mistura, ativo = _audio_fala_com_ruido()
    res = SupressorRuido(backend="espectral").processar(pcm, 16000)
    assert res.backend == "espectral" and res.aplicado is True
    saida = np.frombuffer(res.audio, dtype="<i2").astype(np.float32) / 32768.0

    snr_antes = _rms(mistura[ativo]) / max(_rms(mistura[~ativo]), 1e-9)
    snr_depois = _rms(saida[ativo]) / max(_rms(saida[~ativo]), 1e-9)
    assert snr_depois > snr_antes * 2.0


def test_denoise_falha_do_primeiro_backend_cai_para_o_proximo(monkeypatch):
    from oculos_assistivos.agregados import denoise as dn

    pcm, _mistura, _ativo = _audio_fala_com_ruido()
    monkeypatch.setattr(
        dn, "_backend_disponivel", lambda nome: nome in {"rnnoise", "espectral"}
    )

    def _falha(*args, **kwargs):
        raise RuntimeError("backend quebrou")

    monkeypatch.setattr(dn, "_processar_rnnoise", _falha)
    res = dn.SupressorRuido().processar(pcm, 16000)
    assert res.aplicado is True
    assert res.backend == "espectral"
    assert res.erro is None


def test_denoise_silencio_nao_e_amplificado():
    pcm = b"\x00\x00" * 16000
    res = SupressorRuido().processar(pcm, 16000)
    assert res.aplicado is False
    assert res.audio == pcm
    assert res.ganho_db == 0.0


def test_denoise_stream_rnnoise_equivale_ao_lote_e_mantem_tamanho():
    pytest.importorskip("pyrnnoise")
    pcm, _mistura, _ativo = _audio_fala_com_ruido()
    sup = SupressorRuido(backend="rnnoise")
    sessao_unica = sup.abrir_stream(16000)
    assert sessao_unica is not None
    sessao_unica.alimentar(pcm)
    res_unico = sessao_unica.finalizar()
    assert res_unico.aplicado is True
    assert res_unico.backend == "rnnoise"
    assert res_unico.erro is None
    assert len(res_unico.audio) == len(pcm)
    res_lote = sup.processar(pcm, 16000)
    assert res_lote.aplicado is True
    assert res_lote.audio == res_unico.audio
    assert res_lote.ganho_db == pytest.approx(res_unico.ganho_db)

    sessao_chunks = sup.abrir_stream(16000)
    assert sessao_chunks is not None
    pos = 0
    tamanhos = [640, 1024, 1022, 2048, 1554]
    i = 0
    while pos < len(pcm):
        n_amostras = tamanhos[i % len(tamanhos)]
        i += 1
        bloco = pcm[pos : pos + n_amostras * 2]
        pos += len(bloco)
        sessao_chunks.alimentar(bloco)
    res_chunks = sessao_chunks.finalizar()
    assert res_chunks.aplicado is True
    assert res_chunks.audio == res_unico.audio
    assert res_chunks.ganho_db == pytest.approx(res_unico.ganho_db)

    sessao_silencio = sup.abrir_stream(16000)
    assert sessao_silencio is not None
    silencio = b"\x00\x00" * 1600
    sessao_silencio.alimentar(silencio)
    res_silencio = sessao_silencio.finalizar()
    assert res_silencio.aplicado is False
    assert res_silencio.audio == silencio
    assert res_silencio.ganho_db == 0.0


# ---------------------------------------------------------------- suavização
def _det(x1, y1, x2, y2, classe="chair", conf=0.8, fid=0):
    return Detection(
        frame_id=fid, timestamp=0.0, class_id=0, class_name=classe,
        confidence=conf, x1=x1, y1=y1, x2=x2, y2=y2,
    )


def test_suavizacao_ema_e_nova_trilha():
    sm = SuavizadorDeteccoes(alpha=0.5, usar_supervision=False)
    d1 = _det(0, 0, 10, 10)
    saida1 = sm.suavizar([d1], frame_id=0)
    assert (saida1[0].x1, saida1[0].x2) == (0.0, 10.0)
    assert (d1.x1, d1.x2) == (0.0, 10.0)  # entrada não é mutada

    d2 = _det(4, 0, 14, 10)
    saida2 = sm.suavizar([d2], frame_id=1)
    assert saida2[0].x1 == pytest.approx(2.0)
    assert saida2[0].x2 == pytest.approx(12.0)

    # Outra classe/posição distante não mistura com a trilha anterior
    d3 = _det(100, 0, 110, 10, classe="door")
    saida3 = sm.suavizar([d3], frame_id=2)
    assert (saida3[0].x1, saida3[0].x2) == (100.0, 110.0)

    # Trilhas expiram após max_idle
    assert sm.suavizar([], frame_id=20) == []


def test_suavizacao_com_supervision_quando_disponivel():
    if not status_agregados()["suavizacao"]["disponivel"]:
        pytest.skip("supervision não instalado")
    sm = SuavizadorDeteccoes(alpha=0.5, usar_supervision=True)
    assert sm.usando_supervision is True
    sm.suavizar([_det(0, 0, 10, 10)], frame_id=0)
    saida = sm.suavizar([_det(2, 0, 12, 10)], frame_id=1)
    assert 0.0 <= saida[0].x1 <= 4.0
    assert 10.0 <= saida[0].x2 <= 14.0


# ---------------------------------------------------------------- eventos sonoros
def test_eventos_sonoros_mapeia_perigo_e_sem_direcao():
    sirene = mapear_evento("Siren", 0.9)
    assert sirene.nome_pt == "sirene" and sirene.perigo == "alto"
    desconhecido = mapear_evento("Music", 0.4)
    assert desconhecido.perigo == "baixo"
    texto = descrever_eventos_pt([sirene])
    assert "sirene" in texto and "não informa a direção" in texto
    assert descrever_eventos_pt([]) is None


def test_eventos_sonoros_classificador_com_fake():
    class _FakePANNs:
        labels = ["Siren", "Music", "Car horn"]
        shape = None

        def inference(self, wav):
            self.shape = wav.shape
            return np.array([[0.9, 0.05, 0.7]]), None

    fake = _FakePANNs()
    clf = ClassificadorEventosSonoros(modelo=fake, rotulos=fake.labels)
    eventos = clf.classificar(np.zeros(32000, dtype=np.float32), sample_rate=32000, top_k=3)
    assert fake.shape == (1, 32000)
    assert [e.nome_pt for e in eventos] == ["sirene", "buzina"]
    assert eventos[0].score == pytest.approx(0.9)


# ---------------------------------------------------------------- wake word
def test_wakeword_detecta_melhor_score():
    class _FakeModel:
        def __init__(self):
            self.chamadas = 0

        def predict(self, frame):
            self.chamadas += 1
            return {"hey_jarvis": 0.8 if self.chamadas == 2 else 0.2}

    det = DetectorPalavraAtivacao(model=_FakeModel(), limiar=0.5)
    pcm = np.zeros(2560, dtype="<i2").tobytes()
    res = det.detectar(pcm)
    assert res.ativa is True and res.palavra == "hey_jarvis"
    assert res.score == pytest.approx(0.8)


# ---------------------------------------------------------------- CLIP/SigLIP
def test_verificador_visual_scorer_e_recorte():
    def scorer(frame, frase):
        return 0.9 if "marrom" in frase else 0.1

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    recorte = recortar_regiao(frame, (20, 20, 60, 60), margem=0.1)
    assert recorte.shape[0] == 48 and recorte.shape[1] == 48
    assert recortar_regiao(frame, None) is frame

    ver = VerificadorVisual(scorer=scorer, limiar=0.55)
    ok = ver.verificar(frame, "porta marrom", (20, 20, 60, 60))
    assert ok.ok is True and ok.score == pytest.approx(0.9)
    nao = ver.verificar(frame, "porta azul")
    assert nao.ok is False
    escolha, score = ver.escolher(frame, ["porta azul", "porta marrom"])
    assert escolha == "porta marrom" and score == pytest.approx(0.9)


# ---------------------------------------------------------------- SAHI/tiler
class _FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=np.float32)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor(conf)
        self.cls = _FakeTensor(cls)


def test_sahi_tiler_mapeia_caixas_dos_tiles():
    chamadas = []

    def modelo(img, conf=0.3, imgsz=640, verbose=False):
        chamadas.append(img.shape[:2])
        return [SimpleNamespace(boxes=_FakeBoxes([[10, 10, 30, 30]], [0.9], [0]))]

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    dets = detectar_fatiado(modelo, frame, tile=64, overlap=0.25)
    assert len(chamadas) == 4
    assert len(dets) == 4
    xs = sorted({int(d.x1) for d in dets})
    ys = sorted({int(d.y1) for d in dets})
    assert xs == [10, 46] and ys == [10, 46]


def test_sahi_tiler_quadro_pequeno_roda_uma_vez():
    chamadas = []

    def modelo(img, conf=0.3, imgsz=640, verbose=False):
        chamadas.append(img.shape[:2])
        return [SimpleNamespace(boxes=_FakeBoxes([[1, 2, 3, 4]], [0.8], [0]))]

    dets = detectar_fatiado(modelo, np.zeros((50, 60, 3), dtype=np.uint8))
    assert len(chamadas) == 1 and len(dets) == 1
    assert (dets[0].x1, dets[0].y1, dets[0].class_id) == (1.0, 2.0, 0)


def test_nms_descarta_sobreposicao_da_mesma_classe():
    a = DeteccaoFatiada(0, 0, 10, 10, 0.9, 0)
    b = DeteccaoFatiada(1, 1, 11, 11, 0.8, 0)
    c = DeteccaoFatiada(1, 1, 11, 11, 0.7, 1)
    assert len(_nms([a, b, c], 0.5)) == 2


# ---------------------------------------------------------------- BoxMOT
def test_boxmot_parseia_trilhas():
    class _FakeTracker:
        def __init__(self):
            self.dets = None

        def update(self, dets, frame):
            self.dets = dets
            return np.array([[1, 2, 3, 4, 7, 0.9, 0, 0]], dtype=float)

    fake = _FakeTracker()
    r = RastreadorBoxMOT(tracker=fake)
    dets = [_det(1, 2, 3, 4)]
    dets[0].class_id = 0
    trilhas = r.atualizar(dets, np.zeros((10, 10, 3), dtype=np.uint8))
    assert fake.dets.shape == (1, 6)
    assert len(trilhas) == 1
    assert trilhas[0].tracker_id == 7 and trilhas[0].confidence == pytest.approx(0.9)


# ---------------------------------------------------------------- SpeechBrain
def test_locutor_compara_com_fake():
    class _FakeVerificador:
        def __init__(self, score):
            self.score = score

        def verify_batch(self, a, b):
            return self.score, None

    r = VerificadorLocutor(verificador=_FakeVerificador(0.8), limiar=0.25)
    res = r.comparar(b"\x00\x00" * 16000, b"\x00\x00" * 16000)
    assert res.mesmo is True and res.score == pytest.approx(0.8)

    r2 = VerificadorLocutor(verificador=_FakeVerificador(0.1), limiar=0.25)
    assert r2.comparar(b"", b"").mesmo is False


# ---------------------------------------------------------------- Kokoro
def test_kokoro_sintetiza_e_converte_pcm16():
    class _FakePipe:
        def __call__(self, texto, voice=None, speed=None):
            yield None, None, np.ones(100, dtype=np.float32) * 0.5
            yield None, None, np.ones(50, dtype=np.float32) * -0.5

    sint = SintetizadorKokoro(pipeline=_FakePipe())
    res = sint.sintetizar("olá")
    assert res.disponivel is True and res.audio.shape == (150,)
    assert len(para_pcm16(res.audio)) == 300
    vazio = sint.sintetizar("   ")
    assert vazio.audio.size == 0


# ---------------------------------------------------------------- sherpa KWS
def test_sherpa_kws_com_fake():
    class _FakeStream:
        def accept_waveform(self, sr, amostras):
            self.sr = sr
            self.n = len(amostras)

    class _FakeSpotter:
        def create_stream(self):
            return _FakeStream()

        def is_ready(self, stream):
            return False

        def get_result(self, stream):
            return SimpleNamespace(keyword="oculos")

    det = DetectorKWS(spotter=_FakeSpotter())
    res = det.detectar(b"\x00\x00" * 160)
    assert res.palavra == "oculos" and res.disponivel is True


# ---------------------------------------------------------------- status
def test_status_agregados_tem_todas_as_chaves():
    status = status_agregados()
    for chave in (
        "qualidade", "ocr", "vad", "denoise", "suavizacao", "eventos_sonoros",
        "wakeword", "verificador_visual", "sahi", "boxmot", "locutor",
        "kokoro", "sherpa",
    ):
        assert chave in status
        assert isinstance(status[chave]["disponivel"], bool)
        assert isinstance(status[chave]["ativo"], bool)
    assert status["denoise"]["backend"] == backend_denoise()
    if backend_denoise() != "nenhum":
        assert status["denoise"]["disponivel"] is True
