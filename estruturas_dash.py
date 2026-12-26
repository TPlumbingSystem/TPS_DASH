"""Estruturas do Taió para o dashboard: estereograma (projeção equiárea de Schmidt, hemisfério inferior) e rosetas de direção.

Fontes (somente leitura):
  - medidas de campo com rumo e mergulho:  2_Banco_de_Dados/Unificação/GPKG_Novos/nuvem_pontos_direcoes.gpkg  (fonte_dado = medida_campo)
  - falhas, fraturas e diques da CPRM:     2_Banco_de_Dados/dados_base/geologia_regional_sc.gpkg  (camadas estrutura e dique)
  - lineamentos locais (positivo/negativo): 2_Banco_de_Dados/Unificação/lineamentos_direcoes.gpkg

O que é medido e o que é suposto (rotulado nas figuras, nada é corrigido em silêncio):
  - a coluna azimute_ou_strike_deg é tratada como RUMO (strike) com a regra da mão direita (o plano mergulha para rumo + 90°).
    Essa convenção NÃO está registrada no banco: é uma suposição e aparece escrita no gráfico.
  - rosetas de linhas: comprimento (km) em classes de 10°, simétricas, dentro da área de estudo + 5 km. Rosetas de medidas
    de campo: número de medidas por classe de 10°.
  - o contorno de densidade do estereograma é indicativo (kernel esférico), não um teste de significância.
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import plotly.graph_objects as go
from shapely.geometry import box

CRS_UTM = "EPSG:31982"
TAIO_AREA = (582500.0, 6995000.0, 604500.0, 7029000.0)
AREA_ROSETA = box(*TAIO_AREA).buffer(5000.0)          # Taió + buffer de 5 km (igual ao Panorama 3D)

COR_CLASSE = {
    "acamamento_sedimentar": ("Acamamento sedimentar", "#F4D58D", "circle"),
    "contato_sill_encaixante": ("Contato soleira–encaixante", "#2ECC71", "diamond"),
    "fabrica_interna_intrusao": ("Fábrica interna da intrusão", "#E67E22", "square"),
    "fratura_falha": ("Fratura / falha", "#D81B73", "x"),
}
NOTA_CONVENCAO = "Rumo (strike) pela regra da mão direita: convenção suposta, não registrada no banco de dados"


def carregar_medidas(gpkg):
    g = gpd.read_file(gpkg)
    g = g[(g["fonte_dado"] == "medida_campo") & g["azimute_ou_strike_deg"].notna() & g["dip_deg"].notna()].copy()
    return g


def _projetar(trend, plunge):
    """Projeção equiárea (Schmidt), hemisfério inferior, raio da circunferência = 1. trend/plunge em graus."""
    t, p = np.radians(trend), np.radians(plunge)
    r = np.sqrt(2.0) * np.sin((np.pi / 2 - p) / 2.0)
    return r * np.sin(t), r * np.cos(t)


def polos(strike, dip):
    """Polos dos planos (rumo, mergulho) → trend, plunge do polo."""
    strike, dip = np.asarray(strike, float), np.asarray(dip, float)
    return (strike + 90.0 + 180.0) % 360.0, 90.0 - dip


def _rede(fig, tema):
    th = np.linspace(0, 2 * np.pi, 361)
    fig.add_trace(go.Scatter(x=np.sin(th), y=np.cos(th), mode="lines", line=dict(color=tema["linha"], width=1.4), hoverinfo="skip", showlegend=False))
    for ang in (30, 60):                                   # círculos de mesmo ângulo a partir do centro (a cada 30°)
        r = np.sqrt(2.0) * np.sin(np.radians(ang) / 2.0)
        fig.add_trace(go.Scatter(x=r * np.sin(th), y=r * np.cos(th), mode="lines", line=dict(color=tema["grade"], width=0.8, dash="dot"),
                                 hoverinfo="skip", showlegend=False))
    for a in range(0, 360, 30):                            # raios a cada 30°
        fig.add_trace(go.Scatter(x=[0, np.sin(np.radians(a))], y=[0, np.cos(np.radians(a))], mode="lines",
                                 line=dict(color=tema["grade"], width=0.8, dash="dot"), hoverinfo="skip", showlegend=False))
    for txt, x, y in (("N", 0, 1.09), ("E", 1.09, 0), ("S", 0, -1.09), ("O", -1.09, 0)):
        fig.add_annotation(x=x, y=y, text=f"<b>{txt}</b>", showarrow=False, font=dict(size=12, color=tema["texto"]))


def _densidade(trend, plunge, k=10.0, n=121):
    """Densidade relativa de polos (kernel esférico exp(k(cosθ−1))), em grade x,y dentro da circunferência; máximo = 100."""
    tr, pl = np.radians(np.asarray(trend, float)), np.radians(np.asarray(plunge, float))
    v = np.c_[np.cos(pl) * np.sin(tr), np.cos(pl) * np.cos(tr), -np.sin(pl)]        # vetores unitários (E, N, para baixo)
    gx = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(gx, gx)
    r = np.hypot(X, Y)
    dentro = r <= 1.0
    # inversa da projeção equiárea: r = √2 sin(θ/2), θ = ângulo a partir da vertical
    th = 2.0 * np.arcsin(np.clip(r / np.sqrt(2.0), 0, 1))
    az = np.arctan2(X, Y)
    g = np.stack([np.sin(th) * np.sin(az), np.sin(th) * np.cos(az), -np.cos(th)], axis=-1)   # direção do ponto da grade (hemisf. inferior)
    # polo no hemisfério inferior: eixo é bidirecional, então usa |cos|
    cos = np.abs(g.reshape(-1, 3) @ v.T)
    Z = np.exp(k * (cos - 1.0)).sum(axis=1).reshape(X.shape)
    Z = np.where(dentro, Z / Z[dentro].max() * 100.0, np.nan)
    return gx, Z


def nota_estereograma(n):
    return (f"Projeção equiárea (Schmidt), hemisfério inferior · {n} medidas de campo (polos dos planos). {NOTA_CONVENCAO}. "
            "Contornos brancos = densidade relativa de polos do acamamento (máx. = 100), indicativa, sem teste de significância.")


def montar_estereograma(medidas, tema, altura=600):
    fig = go.Figure()
    _rede(fig, tema)
    todos_t, todos_p = [], []
    ordem = [c for c in COR_CLASSE if (medidas["classificacao"] == c).any()]
    for c in ordem:
        m = medidas[medidas["classificacao"] == c]
        t, p = polos(m["azimute_ou_strike_deg"], m["dip_deg"])
        x, y = _projetar(t, p)
        nome, cor, simb = COR_CLASSE[c]
        hover = [f"{pid}<br>rumo {a:.0f}° / mergulho {d:.0f}°" for pid, a, d in zip(m["ponto_id"], m["azimute_ou_strike_deg"], m["dip_deg"])]
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name=f"{nome} (n={len(m)})", text=hover, hoverinfo="text",
                                 marker=dict(size=7, color=cor, symbol=simb, line=dict(width=0.8, color="#071729"))))
        if c == "acamamento_sedimentar":
            todos_t, todos_p = t, p
    if len(todos_t) >= 5:
        gx, Z = _densidade(todos_t, todos_p)
        fig.add_trace(go.Contour(x=gx, y=gx, z=Z, contours=dict(start=20, end=100, size=20, coloring="none", showlabels=True, labelfont=dict(size=9, color=tema["texto"])),
                                 line=dict(color="#FFFFFF", width=1), hoverinfo="skip", showscale=False, name="Densidade de polos do acamamento (indicativa)",
                                 showlegend=True, legendgroup="dens"))
    fig.update_layout(
        paper_bgcolor=tema["papel"], plot_bgcolor=tema["papel"], height=altura, font=dict(family=tema["fonte"], color=tema["texto"], size=11),
        margin=dict(l=10, r=10, t=48, b=150),
        title=dict(text="<b>Estereograma — polos das medidas de campo</b>", x=0.02, font=dict(size=13)),
        xaxis=dict(visible=False, range=[-1.2, 1.2], scaleanchor="y", constrain="domain"), yaxis=dict(visible=False, range=[-1.2, 1.2]),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10), x=0.0, y=-0.02, xanchor="left", yanchor="top"),
    )
    return fig


def _bins(azimutes, pesos, n=18):
    """Classes de 10° simétricas (0–180 e 180–360). azimutes em graus (módulo 180). Devolve soma por classe (n=18)."""
    a = np.asarray(azimutes, float) % 180.0
    idx = np.minimum((a // 10).astype(int), n - 1)
    out = np.zeros(n)
    np.add.at(out, idx, np.asarray(pesos, float))
    return out


def azimutes_linhas(geoms, area, passo=250.0):
    """Azimutes (0–180) e comprimentos (km) de segmentos de linhas recortadas à área."""
    az, comp = [], []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        inter = g.intersection(area)
        for seg in ([inter] if inter.geom_type == "LineString" else list(getattr(inter, "geoms", []))):
            if seg.geom_type != "LineString" or seg.length < 1:
                continue
            n = max(int(seg.length // passo), 1) + 1
            d = np.linspace(0, seg.length, n)
            pts = [seg.interpolate(x) for x in d]
            for a, b in zip(pts[:-1], pts[1:]):
                dx, dy = b.x - a.x, b.y - a.y
                L = float(np.hypot(dx, dy))
                if L > 0:
                    az.append(float(np.degrees(np.arctan2(dx, dy)) % 180.0)); comp.append(L / 1000.0)
    return np.asarray(az), np.asarray(comp)


def montar_roseta(titulo, azimutes, pesos, cor, tema, unidade, altura=330):
    cont = _bins(azimutes, pesos)
    total = float(cont.sum())
    centros = np.arange(18) * 10 + 5
    theta = np.r_[centros, centros + 180]
    r = np.r_[cont, cont]
    forte = int(np.argmax(cont)) if total > 0 else None
    fig = go.Figure(go.Barpolar(theta=theta, r=r, width=10, marker=dict(color=cor, line=dict(color="#071729", width=0.6)), opacity=0.9,
                                hovertemplate="%{theta:.0f}°<br>%{r:.1f} " + unidade + "<extra></extra>"))
    pref = f" · preferencial {forte*10}–{forte*10+10}°" if forte is not None else ""
    fig.update_layout(
        paper_bgcolor=tema["papel"], plot_bgcolor=tema["papel"], height=altura, font=dict(family=tema["fonte"], color=tema["texto"], size=11),
        margin=dict(l=40, r=40, t=58, b=24), showlegend=False,
        title=dict(text=f"<b>{titulo}</b><br><span style='font-size:10px;opacity:0.75'>{total:.0f} {unidade}{pref}</span>", x=0.02, font=dict(size=13)),
        polar=dict(bgcolor=tema["plot"], angularaxis=dict(rotation=90, direction="clockwise", tickvals=list(range(0, 360, 30)), gridcolor=tema["grade"], linecolor=tema["linha"]),
                   radialaxis=dict(gridcolor=tema["grade"], linecolor=tema["linha"], tickfont=dict(size=9), angle=45)),
    )
    return fig


def carregar_conjuntos(gpkg_regional, gpkg_lineamentos):
    """Conjuntos de linhas (geometrias em UTM 22S) para as rosetas: nome → (geoms, cor)."""
    est = gpd.read_file(gpkg_regional, layer="estrutura").to_crs(CRS_UTM)
    dq = gpd.read_file(gpkg_regional, layer="dique").to_crs(CRS_UTM)
    lin = gpd.read_file(gpkg_lineamentos).to_crs(CRS_UTM)
    return {
        "falha": ("Falhas (CPRM)", list(est.loc[est["categoria"] == "Falha", "geometry"]), "#2563EB"),
        "fratura": ("Fraturas (CPRM)", list(est.loc[est["categoria"] == "Fratura", "geometry"]), "#D81B73"),
        "dique": ("Diques (CPRM)", list(dq.geometry), "#8E44AD"),
        "loc_pos": ("Lineamentos locais (+)", list(lin.loc[lin["tipo"] == "Positivo", "geometry"]), "#F1C40F"),
        "loc_neg": ("Lineamentos locais (−)", list(lin.loc[lin["tipo"] == "Negativo", "geometry"]), "#16A085"),
    }


def montar_rosetas(conjuntos, medidas, tema):
    """Devolve {id_div: figura}. Linhas pelo comprimento (km); medidas de campo pelo número de medidas."""
    figs = {}
    for k, (nome, geoms, cor) in conjuntos.items():
        az, comp = azimutes_linhas(geoms, AREA_ROSETA)
        figs[f"roseta-{k}"] = montar_roseta(nome, az, comp, cor, tema, "km")
    if len(medidas):
        m = medidas[medidas["classificacao"].isin(["fratura_falha", "contato_sill_encaixante", "fabrica_interna_intrusao"])]
        figs["roseta-campo-estr"] = montar_roseta("Rumo das estruturas de campo", m["azimute_ou_strike_deg"], np.ones(len(m)), "#E67E22", tema, "medidas")
        b = medidas[medidas["classificacao"] == "acamamento_sedimentar"]
        figs["roseta-campo-acam"] = montar_roseta("Rumo do acamamento (campo)", b["azimute_ou_strike_deg"], np.ones(len(b)), "#F4D58D", tema, "medidas")
    return figs
