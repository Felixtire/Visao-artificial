"""Geometria 3D aproximada a partir de profundidade monocular métrica.

Etapa 2 do plano de profundidade 3D gratuita:
- retroprojeção pinhole com downsampling (padrão ~160×120 pontos);
- filtro de distância 0,3–8 m;
- plano do chão por RANSAC (limiar 3 cm) -> altura da câmera e altura dos pontos;
- grade de ocupação 3 zonas × faixas de distância × faixas de altura;
- anomalia experimental de degrau/desnível (0,15–0,50 m em 0,6–2,5 m à frente).

Tudo é estimativa aproximada de câmera monocular: não é SLAM nem sensor de
profundidade dedicado e nunca deve ser apresentado como garantia de caminho
livre/seguro. A escala métrica dos modelos Depth Anything V2 Metric é
aproximada (erro varia com cena, luz e superfícies).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .intrinsics import CameraIntrinsics

PROFUNDIDADE_MIN_M = 0.3
PROFUNDIDADE_MAX_M = 8.0
LARGURA_NUVEM_PADRAO = 160
ALTURA_NUVEM_PADRAO = 120
LIMIAR_RANSAC_CHAO_M = 0.03
ALTURA_CAMERA_FALLBACK_M = 1.5

ZONAS = ("left", "center", "right")
# A primeira faixa captura também 0,3–0,5 m (mais perto que o início nominal).
FAIXAS_DISTANCIA: tuple[tuple[str, float, float], ...] = (
    ("0.5-1.2", 0.0, 1.2),
    ("1.2-2.5", 1.2, 2.5),
    ("2.5-4.0", 2.5, 4.0),
    (">4.0", 4.0, float("inf")),
)
FAIXAS_ALTURA: tuple[tuple[str, float, float], ...] = (
    ("chao", 0.0, 0.3),
    ("baixo", 0.3, 1.0),
    ("corpo", 1.0, 2.0),
)
_FAIXA_DIST = 4
_FAIXA_ALT = 3


@dataclass
class PointCloud:
    """Nuvem de pontos esparsa no referencial da câmera (metros).

    `points`: (N, 3) com x direita, y para baixo, z para frente.
    `u`/`v`: pixel original correspondente a cada ponto.
    """

    points: np.ndarray
    u: np.ndarray
    v: np.ndarray
    width: int
    height: int

    def __len__(self) -> int:
        return int(self.points.shape[0])


def _indices_amostragem(total: int, alvo: int) -> np.ndarray:
    if total <= alvo:
        return np.arange(total, dtype=int)
    idx = np.linspace(0.0, float(total - 1), int(alvo))
    return np.unique(np.round(idx).astype(int))


def nuvem_de_pontos(
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    *,
    min_m: float = PROFUNDIDADE_MIN_M,
    max_m: float = PROFUNDIDADE_MAX_M,
    largura_max: int = LARGURA_NUVEM_PADRAO,
    altura_max: int = ALTURA_NUVEM_PADRAO,
) -> PointCloud:
    """Retroprojeta o mapa de profundidade (metros) em nuvem de pontos."""
    mapa = np.asarray(depth_m, dtype=np.float32)
    if mapa.ndim != 2:
        raise ValueError("depth_m deve ser um mapa 2D [H, W]")
    h, w = mapa.shape
    if h == 0 or w == 0:
        vazio = np.zeros((0, 3), dtype=np.float32)
        return PointCloud(vazio, np.zeros(0), np.zeros(0), w, h)
    if intrinsics.width != w or intrinsics.height != h:
        intr = intrinsics.escalar_para(w, h)
    else:
        intr = intrinsics

    escala = min(1.0, largura_max / float(w), altura_max / float(h))
    w_alvo = max(1, int(round(w * escala)))
    h_alvo = max(1, int(round(h * escala)))
    xs = _indices_amostragem(w, w_alvo).astype(np.float32)
    ys = _indices_amostragem(h, h_alvo).astype(np.float32)
    xi = xs.astype(int)
    yi = ys.astype(int)
    z = mapa[np.ix_(yi, xi)].astype(np.float32)
    uu, vv = np.meshgrid(xs, ys)
    valido = np.isfinite(z) & (z >= min_m) & (z <= max_m)
    if not np.any(valido):
        vazio = np.zeros((0, 3), dtype=np.float32)
        return PointCloud(vazio, np.zeros(0), np.zeros(0), w, h)
    u_ok = uu[valido]
    v_ok = vv[valido]
    z_ok = z[valido]
    pts = intr.backproject(u_ok, v_ok, z_ok).astype(np.float32)
    return PointCloud(
        points=pts,
        u=u_ok.astype(np.float32),
        v=v_ok.astype(np.float32),
        width=w,
        height=h,
    )


@dataclass(frozen=True)
class FloorPlane:
    """Plano do chão no referencial da câmera: y = a*x + b*z + c (y para baixo)."""

    a: float
    b: float
    c: float
    camera_height_m: float
    inlier_ratio: float
    n_inliers: int
    threshold_m: float = LIMIAR_RANSAC_CHAO_M
    n_avaliados: int = 0

    @property
    def norma(self) -> float:
        return float(np.sqrt(self.a * self.a + 1.0 + self.b * self.b))

    def altura_acima_do_chao(self, pontos: np.ndarray) -> np.ndarray:
        """Altura aproximada (m) de cada ponto acima do plano do chão."""
        p = np.asarray(pontos, dtype=np.float32)
        if p.size == 0:
            return np.zeros(0, dtype=np.float32)
        return (
            (self.a * p[:, 0] + self.b * p[:, 2] + self.c - p[:, 1])
            / self.norma
        ).astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "detectado": True,
            "camera_height_m": round(float(self.camera_height_m), 3),
            "inlier_ratio": round(float(self.inlier_ratio), 3),
            "n_inliers": int(self.n_inliers),
            "threshold_m": float(self.threshold_m),
        }


def estimar_plano_chao(
    pontos: np.ndarray,
    *,
    threshold_m: float = LIMIAR_RANSAC_CHAO_M,
    altura_min_m: float = 0.4,
    altura_max_m: float = 2.5,
    iteracoes: int = 180,
    min_inliers_ratio: float = 0.08,
    seed: int = 0,
) -> FloorPlane | None:
    """Ajusta o plano do chão por RANSAC (y = a*x + b*z + c) e devolve os inliers."""
    p = np.asarray(pontos, dtype=np.float32)
    if p.ndim != 2 or p.shape[0] < 30 or p.shape[1] < 3:
        return None
    # Candidatos: pontos abaixo do centro óptico e em faixa útil de distância.
    cand = p[(p[:, 1] > 0.10) & (p[:, 2] >= 0.4) & (p[:, 2] <= 7.0)]
    if cand.shape[0] < 30:
        return None
    total_cand = cand.shape[0]
    sub = cand[:: max(1, total_cand // 2000)]
    if sub.shape[0] < 3:
        return None

    rng = np.random.default_rng(int(seed))
    melhor: tuple[float, float, float] | None = None
    melhor_inliers = -1
    n_sub = sub.shape[0]
    for _ in range(max(1, int(iteracoes))):
        ids = rng.choice(n_sub, size=3, replace=False)
        p1, p2, p3 = sub[ids[0]], sub[ids[1]], sub[ids[2]]
        normal = np.cross(p2 - p1, p3 - p1)
        norma_n = float(np.linalg.norm(normal))
        if norma_n < 1e-6:
            continue
        normal = normal / norma_n
        nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
        if abs(ny) < 0.55:  # plano muito inclinado em relação à horizontal
            continue
        d = -(nx * float(p1[0]) + ny * float(p1[1]) + nz * float(p1[2]))
        a = -nx / ny
        b = -nz / ny
        c = -d / ny
        if c <= 0.05:
            continue
        norma = float(np.sqrt(a * a + 1.0 + b * b))
        altura = abs(c) / norma
        if not (altura_min_m <= altura <= altura_max_m):
            continue
        dist = np.abs(a * sub[:, 0] - sub[:, 1] + b * sub[:, 2] + c) / norma
        n_in = int(np.count_nonzero(dist <= threshold_m))
        if n_in > melhor_inliers:
            melhor_inliers = n_in
            melhor = (a, b, c)

    if melhor is None or melhor_inliers < 12:
        return None
    a, b, c = melhor
    norma = float(np.sqrt(a * a + 1.0 + b * b))
    dist = np.abs(a * cand[:, 0] - cand[:, 1] + b * cand[:, 2] + c) / norma
    inliers = cand[dist <= threshold_m]
    if inliers.shape[0] < 12:
        return None
    # Refit por mínimos quadrados nos inliers: resolve [x, z, 1] · [a, b, c] = y
    A = np.column_stack(
        [inliers[:, 0], inliers[:, 2], np.ones(inliers.shape[0], dtype=np.float32)]
    )
    try:
        sol, *_ = np.linalg.lstsq(A, inliers[:, 1], rcond=None)
    except np.linalg.LinAlgError:
        return None
    a2, b2, c2 = float(sol[0]), float(sol[1]), float(sol[2])
    if c2 <= 0.05:
        return None
    norma2 = float(np.sqrt(a2 * a2 + 1.0 + b2 * b2))
    altura2 = abs(c2) / norma2
    if not (altura_min_m <= altura2 <= altura_max_m):
        return None
    dist2 = np.abs(a2 * cand[:, 0] - cand[:, 1] + b2 * cand[:, 2] + c2) / norma2
    n_in2 = int(np.count_nonzero(dist2 <= threshold_m))
    ratio = n_in2 / float(total_cand)
    if ratio < min_inliers_ratio:
        return None
    return FloorPlane(
        a=a2,
        b=b2,
        c=c2,
        camera_height_m=float(altura2),
        inlier_ratio=float(ratio),
        n_inliers=n_in2,
        threshold_m=float(threshold_m),
        n_avaliados=int(total_cand),
    )


@dataclass(frozen=True)
class CelulaGrade3D:
    zona: str
    faixa_distancia: str
    faixa_altura: str
    n_pontos: int
    dist_p10_m: float
    dist_mediana_m: float
    dist_min_m: float
    dist_max_m: float

    def to_dict(self) -> dict:
        return {
            "zona": self.zona,
            "faixa_distancia": self.faixa_distancia,
            "faixa_altura": self.faixa_altura,
            "n_pontos": self.n_pontos,
            "dist_p10_m": round(self.dist_p10_m, 3),
            "dist_mediana_m": round(self.dist_mediana_m, 3),
            "dist_min_m": round(self.dist_min_m, 3),
            "dist_max_m": round(self.dist_max_m, 3),
        }


@dataclass
class GradeOcupacao3D:
    """Grade 3 zonas × 4 faixas de distância × 3 faixas de altura."""

    celulas: dict[tuple[str, str, str], CelulaGrade3D] = field(default_factory=dict)

    def celula_mais_proxima(
        self, zona: str, *, apenas_acima_do_chao: bool = True
    ) -> CelulaGrade3D | None:
        candidatas = [
            c
            for c in self.celulas.values()
            if c.zona == zona
            and (not apenas_acima_do_chao or c.faixa_altura != "chao")
        ]
        if not candidatas:
            return None
        return min(candidatas, key=lambda c: c.dist_p10_m)

    def distancia_minima_por_zona(
        self, *, apenas_acima_do_chao: bool = True
    ) -> dict[str, float]:
        saida: dict[str, float] = {}
        for z in ZONAS:
            cel = self.celula_mais_proxima(
                z, apenas_acima_do_chao=apenas_acima_do_chao
            )
            if cel is not None:
                saida[z] = float(cel.dist_p10_m)
        return saida

    def resumo_pt(self) -> str:
        """Resumo curto em pt-BR com distâncias aproximadas por zona."""
        partes = []
        rotulo = {"left": "à esquerda", "center": "à frente", "right": "à direita"}
        for z in ZONAS:
            cel = self.celula_mais_proxima(z, apenas_acima_do_chao=True)
            if cel is None:
                partes.append(f"{rotulo[z]}: sem pontos acima do chão")
            else:
                partes.append(
                    f"{rotulo[z]}: ponto mais próximo a ~{cel.dist_p10_m:.1f} m "
                    f"(faixa {cel.faixa_altura}, ~{cel.dist_mediana_m:.1f} m mediana)"
                )
        return "Grade 3D aproximada — " + "; ".join(partes) + "."

    def to_dict(self, *, incluir_celulas: bool = True) -> dict:
        saida: dict = {
            "n_celulas": len(self.celulas),
            "dist_min_por_zona_m": {
                k: round(v, 3)
                for k, v in self.distancia_minima_por_zona().items()
            },
        }
        if incluir_celulas:
            saida["celulas"] = [
                c.to_dict()
                for c in sorted(
                    self.celulas.values(),
                    key=lambda c: (c.zona, c.dist_p10_m, c.faixa_altura),
                )
            ]
        return saida


@dataclass(frozen=True)
class StepAnomaly:
    """Possível degrau/desnível à frente — heurística experimental."""

    detectado: bool = False
    altura_m: float | None = None
    distancia_m: float | None = None
    confianca: float = 0.0
    experimental: bool = True
    mensagem: str = ""

    def to_dict(self) -> dict:
        return {
            "detectado": self.detectado,
            "altura_m": round(self.altura_m, 3) if self.altura_m is not None else None,
            "distancia_m": (
                round(self.distancia_m, 2) if self.distancia_m is not None else None
            ),
            "confianca": round(float(self.confianca), 2),
            "experimental": True,
            "mensagem": self.mensagem,
        }


SEM_DEGRAU = StepAnomaly()


def detectar_degrau_experimental(
    pontos: np.ndarray,
    plano: FloorPlane | None,
    *,
    z_min: float = 0.6,
    z_max: float = 2.5,
    x_limite: float = 0.9,
    altura_min_m: float = 0.15,
    altura_max_m: float = 0.50,
    confianca_minima: float = 0.25,
) -> StepAnomaly:
    """Detecta uma superfície elevada (0,15–0,50 m) na faixa central à frente.

    É uma heurística exploratória sobre a grade de alturas: pode confundir
    degraus com caixas, tapetes grossos ou móveis baixos. Sempre experimental.
    """
    if plano is None:
        return SEM_DEGRAU
    p = np.asarray(pontos, dtype=np.float32)
    if p.shape[0] < 40:
        return SEM_DEGRAU
    na_corredor = (
        (p[:, 2] >= z_min)
        & (p[:, 2] <= z_max)
        & (np.abs(p[:, 0]) <= x_limite)
    )
    pts = p[na_corredor]
    if pts.shape[0] < 40:
        return SEM_DEGRAU
    h = plano.altura_acima_do_chao(pts)
    dentro = (h >= -0.15) & (h <= 0.70)
    pts = pts[dentro]
    h = h[dentro]
    if pts.shape[0] < 40:
        return SEM_DEGRAU

    nz, nx = 7, 6
    iz = np.floor((pts[:, 2] - z_min) / (z_max - z_min) * nz).astype(int)
    ix = np.floor((pts[:, 0] + x_limite) / (2.0 * x_limite) * nx).astype(int)
    iz = np.clip(iz, 0, nz - 1)
    ix = np.clip(ix, 0, nx - 1)
    elevadas: set[tuple[int, int]] = set()
    info: dict[tuple[int, int], tuple[int, float, float]] = {}
    for cz in range(nz):
        for cx in range(nx):
            sel = (iz == cz) & (ix == cx)
            n = int(np.count_nonzero(sel))
            if n < 5:
                continue
            med_h = float(np.median(h[sel]))
            med_z = float(np.median(pts[sel, 2]))
            info[(cz, cx)] = (n, med_h, med_z)
            if altura_min_m <= med_h <= altura_max_m:
                elevadas.add((cz, cx))

    if len(elevadas) < 2:
        return SEM_DEGRAU

    # Componentes conexos (4-vizinhos) das células elevadas.
    vistas: set[tuple[int, int]] = set()
    componentes: list[list[tuple[int, int]]] = []
    for inicio in sorted(elevadas):
        if inicio in vistas:
            continue
        pilha = [inicio]
        comp: list[tuple[int, int]] = []
        vistas.add(inicio)
        while pilha:
            c = pilha.pop()
            comp.append(c)
            for dz, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = (c[0] + dz, c[1] + dx)
                if v in elevadas and v not in vistas:
                    vistas.add(v)
                    pilha.append(v)
        componentes.append(comp)

    melhor: StepAnomaly = SEM_DEGRAU
    for comp in componentes:
        if len(comp) < 2:
            continue
        n_pontos = sum(info[c][0] for c in comp)
        if n_pontos < 40:
            continue
        alturas = [info[c][1] for c in comp]
        distancias = [info[c][2] for c in comp]
        altura_med = float(np.median(alturas))
        if not (altura_min_m <= altura_med <= altura_max_m):
            continue
        dist_med = float(np.median(distancias))
        conf = min(
            1.0,
            0.5 * min(1.0, len(comp) / 4.0) + 0.5 * min(1.0, n_pontos / 150.0),
        )
        if conf < confianca_minima:
            continue
        candidato = StepAnomaly(
            detectado=True,
            altura_m=altura_med,
            distancia_m=dist_med,
            confianca=float(round(conf, 2)),
            experimental=True,
            mensagem=(
                f"Possível degrau ou desnível a aproximadamente {dist_med:.1f} m "
                f"à frente, com cerca de {altura_med * 100:.0f} cm de altura "
                "(estimativa experimental; não é garantia)."
            ),
        )
        if (not melhor.detectado) or (candidato.confianca > melhor.confianca) or (
            candidato.confianca == melhor.confianca
            and (candidato.distancia_m or 99.0) < (melhor.distancia_m or 99.0)
        ):
            melhor = candidato
    return melhor


@dataclass
class GeometryAnalysis:
    """Resultado completo da análise geométrica de um frame métrico."""

    grade: GradeOcupacao3D
    plano_chao: FloorPlane | None
    degrau: StepAnomaly
    intrinsics: CameraIntrinsics
    camera_height_m: float
    floor_detectado: bool
    n_pontos: int
    largura_nuvem: int
    altura_nuvem: int
    altura_fallback_m: float = ALTURA_CAMERA_FALLBACK_M

    def resumo_pt(self) -> str:
        base = self.grade.resumo_pt()
        if not self.floor_detectado:
            base += (
                f" Chão não identificado com confiança; altura de câmera assumida "
                f"~{self.altura_fallback_m:.1f} m."
            )
        else:
            base += f" Altura de câmera estimada ~{self.camera_height_m:.1f} m."
        if self.degrau.detectado:
            base += " " + self.degrau.mensagem
        return base

    def to_dict(self, *, incluir_celulas: bool = True) -> dict:
        return {
            "n_pontos": int(self.n_pontos),
            "resolucao_nuvem": [self.largura_nuvem, self.altura_nuvem],
            "camera_height_m": round(float(self.camera_height_m), 3),
            "floor_detectado": bool(self.floor_detectado),
            "plano_chao": (
                self.plano_chao.to_dict() if self.plano_chao is not None else None
            ),
            "degrau": self.degrau.to_dict(),
            "grade": self.grade.to_dict(incluir_celulas=incluir_celulas),
            "fov_h_deg": round(float(self.intrinsics.fov_h_efetivo_deg), 1),
            "intrinsics_source": self.intrinsics.source,
            "resumo": self.resumo_pt(),
        }


def analisar_geometria(
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    *,
    min_m: float = PROFUNDIDADE_MIN_M,
    max_m: float = PROFUNDIDADE_MAX_M,
    largura_max: int = LARGURA_NUVEM_PADRAO,
    altura_max: int = ALTURA_NUVEM_PADRAO,
    threshold_chao_m: float = LIMIAR_RANSAC_CHAO_M,
    iteracoes_ransac: int = 180,
) -> GeometryAnalysis:
    """Analisa o mapa métrico: nuvem, plano do chão, grade 3D e degrau."""
    nuvem = nuvem_de_pontos(
        depth_m,
        intrinsics,
        min_m=min_m,
        max_m=max_m,
        largura_max=largura_max,
        altura_max=altura_max,
    )
    pontos = nuvem.points
    plano = estimar_plano_chao(
        pontos, threshold_m=threshold_chao_m, iteracoes=iteracoes_ransac
    )
    if plano is not None:
        alturas = plano.altura_acima_do_chao(pontos)
        camera_height = float(plano.camera_height_m)
        floor_ok = True
    else:
        alturas = (
            ALTURA_CAMERA_FALLBACK_M - pontos[:, 1]
            if pontos.shape[0]
            else np.zeros(0, dtype=np.float32)
        )
        camera_height = ALTURA_CAMERA_FALLBACK_M
        floor_ok = False

    grade = GradeOcupacao3D()
    if pontos.shape[0]:
        w = max(1, nuvem.width)
        u_norm = nuvem.u / float(w)
        zona_idx = np.where(
            u_norm < 1.0 / 3.0, 0, np.where(u_norm < 2.0 / 3.0, 1, 2)
        ).astype(np.int32)
        dist_idx = np.digitize(
            pontos[:, 2], [b[1] for b in FAIXAS_DISTANCIA[1:]]
        ).astype(np.int32)
        alt_idx = np.where(
            alturas < 0.3,
            0,
            np.where(alturas < 1.0, 1, np.where(alturas <= 2.0, 2, -1)),
        ).astype(np.int32)
        validos = np.isfinite(alturas) & (alt_idx >= 0)
        if np.any(validos):
            z_ok = pontos[validos, 2]
            z_idx = zona_idx[validos]
            d_idx = dist_idx[validos]
            a_idx = alt_idx[validos]
            chave = (z_idx * _FAIXA_DIST + d_idx) * _FAIXA_ALT + a_idx
            for k in np.unique(chave):
                sel = chave == k
                zs = z_ok[sel]
                ki = int(k)
                ai = ki % _FAIXA_ALT
                resto = ki // _FAIXA_ALT
                di = resto % _FAIXA_DIST
                zi = resto // _FAIXA_DIST
                zona = ZONAS[zi]
                faixa_d = FAIXAS_DISTANCIA[di][0]
                faixa_a = FAIXAS_ALTURA[ai][0]
                grade.celulas[(zona, faixa_d, faixa_a)] = CelulaGrade3D(
                    zona=zona,
                    faixa_distancia=faixa_d,
                    faixa_altura=faixa_a,
                    n_pontos=int(zs.size),
                    dist_p10_m=float(np.percentile(zs, 10)),
                    dist_mediana_m=float(np.median(zs)),
                    dist_min_m=float(np.min(zs)),
                    dist_max_m=float(np.max(zs)),
                )

    degrau = detectar_degrau_experimental(pontos, plano)
    return GeometryAnalysis(
        grade=grade,
        plano_chao=plano,
        degrau=degrau,
        intrinsics=intrinsics,
        camera_height_m=camera_height,
        floor_detectado=floor_ok,
        n_pontos=len(nuvem),
        largura_nuvem=nuvem.width,
        altura_nuvem=nuvem.height,
    )
