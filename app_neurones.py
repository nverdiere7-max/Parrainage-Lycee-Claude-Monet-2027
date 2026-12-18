"""
Découvrir un réseau de neurones
Application Streamlit — projet lycée (terminales spé maths / maths expertes)
Lancement local :  streamlit run app_neurones.py

Tous les calculs du réseau sont écrits ici avec numpy, sans bibliothèque
d'apprentissage : on peut lire chaque formule.
"""

import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Découvrir un réseau de neurones", layout="wide")

VERT, ROUGE = "#27ae60", "#c0392b"
ECHELLE = [[0, "#f5b7b1"], [0.5, "#ffffff"], [1, "#abebc6"]]   # rouge -> blanc -> vert


def sigmoide(z):
    return 1 / (1 + np.exp(-z))


def titre(t, explication=""):
    """Titre d'une figure, avec en dessous une phrase qui aide à la lire."""
    texte = f"<b>{t}</b>"
    if explication:
        texte += f"<br><span style='font-size:13px;color:#555'>{explication}</span>"
    return dict(text=texte, x=0, xanchor="left", y=0.97, yanchor="top", pad=dict(t=6))


def fr(x, n=2):
    """Nombre écrit à la française."""
    return f"{x:.{n}f}".replace(".", ",")


def frl(x, n=2):
    """Nombre écrit à la française, dans une formule LaTeX (virgule sans espace)."""
    return f"{x:.{n}f}".replace(".", "{,}")


# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------
@st.cache_data
def donnees_examen():
    """Notes d'écrit et d'oral de 60 candidats. Admis si 0,6 × écrit + 0,4 × oral ≥ 10
    (avec un petit aléa : le jury n'est pas une machine)."""
    rng = np.random.default_rng(1)
    n = 60
    ecrit = np.round(rng.uniform(2, 19, n), 1)
    oral = np.round(rng.uniform(2, 19, n), 1)
    admis = ((0.6 * ecrit + 0.4 * oral + rng.normal(0, 0.6, n)) >= 10).astype(float)
    return ecrit, oral, admis


@st.cache_data
def donnees_plantes():
    """200 plantes. Une plante pousse bien si 15 °C ≤ température ≤ 30 °C et humidité ≥ 40 %."""
    rng = np.random.default_rng(2)
    n = 200
    temp = np.round(rng.uniform(0, 40, n), 1)
    hum = np.round(rng.uniform(0, 100, n), 0)
    pousse = ((temp >= 15) & (temp <= 30) & (hum >= 40)).astype(float)
    return temp, hum, pousse


ECRIT, ORAL, ADMIS = donnees_examen()
X_EXAMEN = np.c_[ECRIT / 20, ORAL / 20]          # notes ramenées entre 0 et 1
TEMP, HUM, POUSSE = donnees_plantes()
X_PLANTES = np.c_[TEMP / 40, HUM / 100]          # grandeurs ramenées entre 0 et 1


# ---------------------------------------------------------------------------
# Un neurone : calculs
# ---------------------------------------------------------------------------
def neurone(X, w1, w2, b):
    return sigmoide(w1 * X[:, 0] + w2 * X[:, 1] + b)


def cout(p, y):
    """Moyenne des carrés des écarts."""
    return float(np.mean((p - y) ** 2))


def score(p, y):
    return float(np.mean((p > 0.5) == (y > 0.5)))


def gradient_neurone(X, y, w1, w2, b):
    """Dérivées du coût par rapport à w1, w2 et b."""
    p = neurone(X, w1, w2, b)
    d = 2 * (p - y) * p * (1 - p) / len(y)
    return float(d @ X[:, 0]), float(d @ X[:, 1]), float(d.sum())


# ---------------------------------------------------------------------------
# Graphiques
# ---------------------------------------------------------------------------
LECTURE_CARTE = ("Fond vert : le neurone répond « admis ». Fond rouge : il répond « refusé ».<br>"
                 "Pointillés : la frontière, là où la réponse vaut exactement 0,5.")


def carte_examen(w1, w2, b, t="Les 60 candidats et la réponse du neurone", explication=LECTURE_CARTE):
    """Fond coloré selon la réponse du neurone, points des candidats, frontière."""
    g = np.linspace(0, 20, 121)
    E, O = np.meshgrid(g, g)
    P = sigmoide(w1 * E / 20 + w2 * O / 20 + b)
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=g, y=g, z=P, colorscale=ECHELLE, zmin=0, zmax=1, opacity=0.8,
                             colorbar=dict(title="réponse<br>du neurone"), hoverinfo="skip"))
    visible = False
    if abs(w2) > 1e-9:
        xs = np.array([0, 20])
        ys = -(w1 * xs / 20 + b) / w2 * 20
        visible = ys.min() <= 20 and ys.max() >= 0
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="black", dash="dash", width=3),
                                 name="frontière (réponse = 0,5)"))
    elif abs(w1) > 1e-9:
        xv = -b / w1 * 20
        visible = 0 <= xv <= 20
        fig.add_trace(go.Scatter(x=[xv, xv], y=[0, 20], mode="lines",
                                 line=dict(color="black", dash="dash", width=3), name="frontière (réponse = 0,5)"))
    if not visible:
        fig.add_annotation(x=10, y=19, showarrow=False, bgcolor="white", bordercolor="black", borderwidth=1,
                           text="Avec ces réglages, la frontière passe en dehors du graphique.")
    for val, nom, coul, symb in [(1, "admis", VERT, "circle"), (0, "refusé", ROUGE, "x")]:
        m = ADMIS == val
        fig.add_trace(go.Scatter(x=ECRIT[m], y=ORAL[m], mode="markers", name=nom,
                                 marker=dict(color=coul, size=9, symbol=symb,
                                             line=dict(width=1, color="black"))))
    fig.update_layout(height=580, title=titre(t, explication), margin=dict(t=100),
                      xaxis=dict(title="note d'écrit", range=[0, 20], constrain="domain"),
                      yaxis=dict(title="note d'oral", range=[0, 20], scaleanchor="x"),
                      legend=dict(orientation="h", y=-0.15))
    return fig


# ---------------------------------------------------------------------------
# Réseau à une couche cachée : calculs
# ---------------------------------------------------------------------------
def init_reseau(h, graine, zero=False):
    """Poids de départ : tirés au hasard (graine = numéro du tirage), ou tous nuls."""
    if zero:
        return dict(W1=np.zeros((h, 2)), b1=np.zeros(h), W2=np.zeros(h), b2=0.0)
    r = np.random.default_rng(graine)
    return dict(W1=r.normal(0, 1, (h, 2)), b1=r.normal(0, 1, h), W2=r.normal(0, 1, h), b2=0.0)


COULEURS_N = ["#1f77b4", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]


def droite_neurone(R, j):
    """Droite du neurone caché j dans le plan (température en °C, humidité en %)."""
    a1, a2 = R["W1"][j]
    c0 = R["b1"][j]
    if abs(a2) > 1e-9:
        xs = np.array([0, 40])
        return xs, -(a1 * xs / 40 + c0) / a2 * 100
    if abs(a1) > 1e-9:
        return np.array([-c0 / a1 * 40] * 2), np.array([0, 100])
    return None, None


def propager(R, X):
    A = sigmoide(X @ R["W1"].T + R["b1"])        # sorties des neurones cachés
    p = sigmoide(A @ R["W2"] + R["b2"])          # sortie du réseau
    return A, p


def entrainer(R, X, y, pas, iterations):
    n = len(y)
    for _ in range(iterations):
        A, p = propager(R, X)
        d2 = 2 * (p - y) * p * (1 - p) / n
        gW2, gb2 = A.T @ d2, d2.sum()
        dA = np.outer(d2, R["W2"]) * A * (1 - A)
        gW1, gb1 = dA.T @ X, dA.sum(0)
        R["W1"] -= pas * gW1
        R["b1"] -= pas * gb1
        R["W2"] -= pas * gW2
        R["b2"] -= pas * gb2
    return R


def matrice_latex(M):
    M = np.atleast_2d(M)
    lignes = [" & ".join(frl(v) for v in ligne) for ligne in M]
    return r"\begin{pmatrix}" + r" \\ ".join(lignes) + r"\end{pmatrix}"


# ---------------------------------------------------------------------------
# Dessin d'un neurone
# ---------------------------------------------------------------------------
BLEU, ORANGE = "#2c6fbb", "#e67e22"


def dessin_neurone(w1, w2, b):
    """Schéma d'un neurone : deux entrées, les poids sur les flèches, la somme, la sigmoïde, la réponse."""
    fig = go.Figure()

    def fleche(x0, y0, x1, y1, coul="black", ep=2):
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=ep, arrowcolor=coul, text="")

    wmax = max(abs(w1), abs(w2), 1e-9)
    for y, w, nom, lab in ((1, w1, "w₁", "x₁ = écrit / 20"), (-1, w2, "w₂", "x₂ = oral / 20")):
        coul = BLEU if w >= 0 else ORANGE
        fleche(0.95, y, 2.55, 0.18 * y, coul, 1.5 + 4 * abs(w) / wmax)
        fig.add_annotation(x=0.45, y=y, text=lab, showarrow=False, bgcolor="#d6eaf8",
                           bordercolor="black", borderwidth=1, borderpad=6, font=dict(size=16))
        fig.add_annotation(x=1.75, y=0.62 * y + 0.18 * y, text=f"× {nom} = {fr(w, 1)}", showarrow=False,
                           font=dict(size=16, color=coul))
    fleche(3, -1.25, 3, -0.42)
    fig.add_annotation(x=3, y=-1.42, text=f"+ b = {fr(b, 1)}", showarrow=False, font=dict(size=16))
    fig.add_trace(go.Scatter(x=[3, 5], y=[0, 0], mode="markers+text", text=["Σ", "σ"],
                             textfont=dict(size=24), hoverinfo="skip", showlegend=False,
                             marker=dict(size=[70, 56], color=["#fdebd0", "#fdebd0"],
                                         line=dict(color="black", width=1.5))))
    fig.add_annotation(x=3, y=0.72, text="z = w₁ x₁ + w₂ x₂ + b", showarrow=False, font=dict(size=15))
    fleche(3.5, 0, 4.6, 0)
    fig.add_annotation(x=4.05, y=0.2, text="z", showarrow=False, font=dict(size=14))
    fleche(5.4, 0, 6.45, 0)
    fig.add_annotation(x=5, y=0.62, text="σ(z) = 1 / (1 + e<sup>−z</sup>)", showarrow=False, font=dict(size=15))
    fig.add_annotation(x=7.35, y=0, showarrow=False, align="left", bordercolor="black", borderwidth=1,
                       borderpad=6, bgcolor="white", font=dict(size=15),
                       text="réponse entre 0 et 1<br>> 0,5 : « admis »<br>≤ 0,5 : « refusé »")
    fig.update_xaxes(visible=False, range=[-0.3, 8.4])
    fig.update_yaxes(visible=False, range=[-1.7, 1.45])
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=90, b=0), plot_bgcolor="white",
                      title=titre("Schéma du neurone",
                                  "Les valeurs de w₁, w₂ et b sont celles que vous choisissez avec les curseurs plus bas.<br>"
                                  "Flèche bleue : poids positif. Flèche orange : poids négatif. "
                                  "Plus la flèche est épaisse, plus l'entrée compte."))
    return fig


def dessin_reseau(R):
    """Schéma du réseau de l'onglet 5 : 2 entrées, h neurones cachés, 1 neurone de sortie."""
    W1, b1, W2, b2 = R["W1"], R["b1"], R["W2"], R["b2"]
    h = len(b1)
    fig = go.Figure()
    wmax = max(np.abs(W1).max(), np.abs(W2).max(), 1e-9)
    ecrire = h <= 3                                  # au-delà, trop de nombres : on ne garde que les couleurs

    def fleche(x0, y0, x1, y1, w, texte=None, pos=0.5):
        coul = BLEU if w >= 0 else ORANGE
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", text="",
                           showarrow=True, arrowhead=2, arrowsize=0.8, arrowwidth=1 + 4 * abs(w) / wmax,
                           arrowcolor=coul)
        if texte:
            fig.add_annotation(x=x0 + pos * (x1 - x0), y=y0 + pos * (y1 - y0) + 0.12, text=texte,
                               showarrow=False, font=dict(size=13, color=coul), bgcolor="rgba(255,255,255,0.8)")

    ye = np.array([0.9, -0.9])
    yc = np.linspace(1, -1, h) * (0.55 * (h - 1)) if h > 1 else np.zeros(1)
    for i, (y, lab) in enumerate(zip(ye, ["x₁ = température / 40", "x₂ = humidité / 100"])):
        fig.add_annotation(x=0.2, y=y, text=lab, showarrow=False, bgcolor="#d6eaf8", bordercolor="black",
                           borderwidth=1, borderpad=6, font=dict(size=14))
        for j in range(h):
            fleche(1.35, y, 3.75, yc[j] + 0.1 * (y - yc[j]) / 2, W1[j, i],
                   f"{fr(W1[j, i], 1)}" if ecrire else None, pos=0.3 if i == 0 else 0.45)
    for j in range(h):
        fleche(4.25, yc[j], 6.15, 0, W2[j], f"{fr(W2[j], 1)}" if ecrire else None, pos=0.55)
        fig.add_annotation(x=4, y=yc[j] - 0.42, text=f"b = {fr(b1[j], 1)}" if ecrire else "", showarrow=False,
                           font=dict(size=12))
    fig.add_trace(go.Scatter(x=[4] * h + [6.4], y=list(yc) + [0], mode="markers+text",
                             text=[f"N{j + 1}" for j in range(h)] + ["S"], textfont=dict(size=16),
                             marker=dict(size=46, color=["#fdebd0"] * h + ["#d5f5e3"],
                                         line=dict(color="black", width=1.5)),
                             hoverinfo="skip", showlegend=False))
    fig.add_annotation(x=6.4, y=-0.45, text=f"b = {fr(b2, 1)}" if ecrire else "", showarrow=False, font=dict(size=12))
    fig.add_annotation(x=7.3, y=0, ax=6.65, ay=0, xref="x", yref="y", axref="x", ayref="y", text="",
                       showarrow=True, arrowhead=2, arrowwidth=2, arrowcolor="black", standoff=0, startstandoff=0)
    fig.add_annotation(x=8.25, y=0, showarrow=False, align="left", bordercolor="black", borderwidth=1,
                       borderpad=6, bgcolor="white", font=dict(size=14),
                       text="réponse entre 0 et 1<br>> 0,5 : « pousse bien »<br>≤ 0,5 : « pousse mal »")
    haut = max(1.2, yc.max() + 0.7)
    for x, t in ((0.2, "entrées"), (4, f"couche cachée ({h} neurone{'s' if h > 1 else ''})"), (6.4, "sortie")):
        fig.add_annotation(x=x, y=haut, text=f"<i>{t}</i>", showarrow=False, font=dict(size=13, color="#555"))
    fig.update_xaxes(visible=False, range=[-1.1, 9.3])
    fig.update_yaxes(visible=False, range=[min(-1.3, yc.min() - 0.7), haut + 0.25])
    explication = ("Chaque cercle est un neurone comme celui de l'onglet 1 : somme pondérée, biais, puis sigmoïde σ.<br>"
                   "Flèche bleue : poids positif. Flèche orange : poids négatif. Plus la flèche est épaisse, "
                   "plus le poids compte.")
    if not ecrire:
        explication += "<br>Au-delà de 3 neurones cachés, les valeurs des poids sont dans l'encadré « Le calcul avec des matrices »."
    fig.update_layout(height=max(380, 150 + 95 * h), margin=dict(l=0, r=0, t=110, b=0), plot_bgcolor="white",
                      title=titre("Schéma du réseau : les poids changent pendant l'entraînement", explication))
    return fig


# ---------------------------------------------------------------------------
# Les programmes Python affichés à la fin de chaque onglet
# ---------------------------------------------------------------------------
PROGRAMME_1 = r"""
import numpy as np

# --- Les données : 60 candidats fictifs -------------------------------------
# On tire les notes au hasard, toujours de la même façon (graine 1),
# pour retrouver exactement les candidats de l'application.
rng = np.random.default_rng(1)
n = 60
ecrit = np.round(rng.uniform(2, 19, n), 1)    # tableau de 60 notes d'écrit
oral = np.round(rng.uniform(2, 19, n), 1)     # tableau de 60 notes d'oral
admis = ((0.6 * ecrit + 0.4 * oral + rng.normal(0, 0.6, n)) >= 10).astype(float)
# les étiquettes : admis vaut 1.0 pour un candidat admis et 0.0 pour un candidat refusé

# --- Le neurone -----------------------------------------------------------
def sigmoide(z):
    return 1 / (1 + np.exp(-z))

def neurone(x1, x2, w1, w2, b):
    z = w1 * x1 + w2 * x2 + b      # somme pondérée, plus le biais
    return sigmoide(z)              # réponse entre 0 et 1

# Vos réglages (ceux des curseurs de l'onglet 1)
w1, w2, b = «W1», «W2», «B»

# Avec numpy, une opération sur un tableau se fait sur toutes ses cases à la fois :
# ecrit / 20 divise les 60 notes d'un coup, et reponse contient 60 nombres.
x1 = ecrit / 20
x2 = oral / 20
reponse = neurone(x1, x2, w1, w2, b)

# Le candidat numéro 1 (en Python, on compte à partir de 0)
print("Candidat 1 : écrit =", ecrit[0], ", oral =", oral[0])
print("  réponse du neurone :", round(reponse[0], 3))
print("  le neurone dit :", "admis" if reponse[0] > 0.5 else "refusé")
print("  le jury a dit  :", "admis" if admis[0] == 1 else "refusé")

# Bonnes réponses sur les 60 candidats
dit_admis = reponse > 0.5          # tableau de True / False
vraiment_admis = admis == 1
bonnes = np.sum(dit_admis == vraiment_admis)
print("Bonnes réponses :", bonnes, "sur", n, "soit", round(100 * bonnes / n), "%")
"""

PROGRAMME_2 = r"""
import numpy as np

def sigmoide(z):
    return 1 / (1 + np.exp(-z))

# Un tableau de valeurs de z, de -6 à 6 avec un pas de 1
z = np.arange(-6, 7, 1)
print("   z   sigma(z)")
for valeur in z:
    print(f"{valeur:4d}   {sigmoide(valeur):.4f}")

# Vérification numérique de sigma'(z) = sigma(z) * (1 - sigma(z))
# On approche la dérivée par un taux d'accroissement avec un petit h.
h = 1e-6
for valeur in [-2, 0, 1, 3]:
    taux = (sigmoide(valeur + h) - sigmoide(valeur)) / h
    formule = sigmoide(valeur) * (1 - sigmoide(valeur))
    print(f"z = {valeur:2d} : taux d'accroissement = {taux:.6f}, formule = {formule:.6f}")

# Multiplier w1, w2 et b par k revient à multiplier z par k :
# la frontière (z = 0) ne bouge pas, mais la réponse devient plus tranchée.
for k in [0.5, 1, 5]:
    print(f"k = {k} : sigma(k * 0,4) = {sigmoide(k * 0.4):.3f}")
"""

PROGRAMME_3 = r"""
import numpy as np

# --- Les données (les mêmes que dans l'application) -----------------------
rng = np.random.default_rng(1)
n = 60
ecrit = np.round(rng.uniform(2, 19, n), 1)
oral = np.round(rng.uniform(2, 19, n), 1)
admis = ((0.6 * ecrit + 0.4 * oral + rng.normal(0, 0.6, n)) >= 10).astype(float)
x1, x2 = ecrit / 20, oral / 20

def sigmoide(z):
    return 1 / (1 + np.exp(-z))

def cout(w1, w2, b):
    reponse = sigmoide(w1 * x1 + w2 * x2 + b)
    ecarts = reponse - admis              # 60 écarts
    return np.mean(ecarts ** 2)          # moyenne des carrés des écarts

# Vos réglages (ceux des curseurs de l'onglet 1)
w1, w2, b = «W1», «W2», «B»
print("Coût avec vos réglages :", round(cout(w1, w2, b), 3))

# On garde w2 et b, et on essaie 401 valeurs de w1 entre -20 et 20
valeurs_w1 = np.linspace(-20, 20, 401)
couts = [cout(v, w2, b) for v in valeurs_w1]
meilleur = valeurs_w1[np.argmin(couts)]   # argmin donne la position du plus petit coût
print("Meilleur w1 (w2 et b fixés) :", round(meilleur, 1), "coût :", round(min(couts), 3))
"""

PROGRAMME_4 = r"""
import numpy as np

# --- Les données (les mêmes que dans l'application) -----------------------
rng = np.random.default_rng(1)
n = 60
ecrit = np.round(rng.uniform(2, 19, n), 1)
oral = np.round(rng.uniform(2, 19, n), 1)
y = ((0.6 * ecrit + 0.4 * oral + rng.normal(0, 0.6, n)) >= 10).astype(float)  # étiquettes (1 = admis)
x1, x2 = ecrit / 20, oral / 20

def sigmoide(z):
    return 1 / (1 + np.exp(-z))

# --- La descente de gradient ------------------------------------------------
w1, w2, b = 0.0, 0.0, 0.0     # on part de zéro
eta = «ETA»                    # pas d'apprentissage

for etape in range(1, 1001):
    z = w1 * x1 + w2 * x2 + b
    p = sigmoide(z)                      # 60 réponses du neurone
    # Dérivées du coût C = moyenne des (p - y)^2.
    # p = sigma(z) est une fonction composée : on dérive en chaîne.
    #   dC/dp = 2 (p - y) / n      et      dp/dz = sigma'(z) = p (1 - p)
    #   dz/dw1 = x1,  dz/dw2 = x2,  dz/db = 1
    d = 2 * (p - y) * p * (1 - p) / n
    dC_dw1 = np.sum(d * x1)
    dC_dw2 = np.sum(d * x2)
    dC_db = np.sum(d)
    # On fait un petit pas dans le sens où le coût diminue
    w1 = w1 - eta * dC_dw1
    w2 = w2 - eta * dC_dw2
    b = b - eta * dC_db
    if etape in (1, 10, 100, 1000):
        cout = np.mean((p - y) ** 2)
        bonnes = np.mean((p > 0.5) == (y == 1))
        print(f"pas {etape:4d} : coût = {cout:.3f}, bonnes réponses = {100 * bonnes:.0f} %")

print(f"Réglages trouvés : w1 = {w1:.2f}, w2 = {w2:.2f}, b = {b:.2f}")
print(f"Rapport w1 / w2 = {w1 / w2:.2f}")
"""

PROGRAMME_5 = r"""
import numpy as np

# --- Les données : 200 plantes fictives ---------------------------------------
rng = np.random.default_rng(2)
n = 200
temp = np.round(rng.uniform(0, 40, n), 1)
hum = np.round(rng.uniform(0, 100, n), 0)
y = ((temp >= 15) & (temp <= 30) & (hum >= 40)).astype(float)   # étiquettes : 1 = pousse bien
# X est un tableau à 200 lignes (une par plante) et 2 colonnes (les deux entrées)
X = np.column_stack([temp / 40, hum / 100])

def sigmoide(z):
    return 1 / (1 + np.exp(-z))

# --- Le réseau : 2 entrées, h neurones cachés, 1 sortie -----------------------
h = «H»                                     # nombre de neurones cachés
r = np.random.default_rng(«GRAINE»)          # poids de départ tirés au hasard
W1 = r.normal(0, 1, (h, 2))     # une ligne de 2 poids par neurone caché
b1 = r.normal(0, 1, h)          # un biais par neurone caché
W2 = r.normal(0, 1, h)          # un poids par neurone caché, vers la sortie
b2 = 0.0
eta = «ETA»

for iteration in range(1, 3001):
    # Propagation : X @ W1.T calcule les sommes pondérées des 200 plantes
    # pour tous les neurones cachés d'un coup (produit de matrices).
    A = sigmoide(X @ W1.T + b1)     # 200 x h : réponses des neurones cachés
    p = sigmoide(A @ W2 + b2)       # 200 : réponses du réseau
    # Rétropropagation : on dérive en chaîne, de la sortie vers l'entrée.
    d2 = 2 * (p - y) * p * (1 - p) / n            # erreur au neurone de sortie
    gW2, gb2 = A.T @ d2, np.sum(d2)
    dA = np.outer(d2, W2) * A * (1 - A)          # erreur renvoyée aux neurones cachés
    gW1, gb1 = dA.T @ X, dA.sum(axis=0)
    # Descente de gradient sur tous les réglages
    W1 = W1 - eta * gW1
    b1 = b1 - eta * gb1
    W2 = W2 - eta * gW2
    b2 = b2 - eta * gb2
    if iteration in (1, 100, 1000, 3000):
        cout = np.mean((p - y) ** 2)
        bonnes = np.mean((p > 0.5) == (y == 1))
        print(f"itération {iteration:4d} : coût = {cout:.3f}, bonnes réponses = {100 * bonnes:.0f} %")

print("Nombre de réglages :", W1.size + b1.size + W2.size + 1)
"""


def partage(spec, nom):
    """Page coupée en colonnes, avec un trait vertical entre elles."""
    return st.container(key=f"partage_{nom}").columns(spec, gap="large")


SITUATION = {"jury": dict(nom="Situation 1 – Le jury", couleur="#2e86c1", fond="#eaf2fb",
                          texte="60 candidats fictifs, avec leur note d'écrit et leur note d'oral. "
                                "Le neurone doit dire si chaque candidat est admis ou refusé."),
             "plantes": dict(nom="Situation 2 – Les plantes", couleur="#229954", fond="#e9f7ef",
                             texte="200 plantes fictives, avec la température et l'humidité de l'air. "
                                   "Le réseau doit dire si chaque plante pousse bien ou mal.")}
situation_courante = "jury"


def bandeau(cle):
    """Rappel, en haut d'un onglet, de la situation étudiée."""
    global situation_courante
    situation_courante = cle
    S = SITUATION[cle]
    st.markdown(f"<div style='border-left:8px solid {S['couleur']}; background:{S['fond']}; "
                f"padding:0.6rem 1rem; border-radius:4px; margin-bottom:1rem'>"
                f"<b style='color:{S['couleur']}'>{S['nom']}</b> · {S['texte']}</div>",
                unsafe_allow_html=True)


def signature():
    """Mention en bas de chaque onglet."""
    st.markdown("<hr style='margin:2rem 0 0.5rem 0'><p style='color:#555; text-align:center'>"
                "Créé par Nathalie Verdière (LMAH, Université Le Havre Normandie) dans le cadre du parrainage d'une classe de terminale du lycée Claude Monet (2026/2027), en lien avec le projet ANR QUANTASTIC.</p>", unsafe_allow_html=True)


def figure(fig, cle):
    """Une figure dans un encadré, bordé de la couleur de la situation."""
    with st.container(border=True, key=f"fig{situation_courante}_{cle}"):
        st.plotly_chart(fig, width="stretch", key=cle)


def nombre(x):
    """Écriture d'un réglage dans un programme Python (avec un point)."""
    return f"{float(x):g}"


def bloc_programme(code, fichier, explication):
    """Encadré repliable : le programme, un bouton pour l'exécuter ici, un bouton pour le télécharger."""
    with st.expander("Le programme en Python (avec numpy)"):
        st.markdown(explication)
        st.code(code, language="python")
        c1, c2 = st.columns(2)
        if c1.button("Exécuter le programme", key=f"exec_{fichier}"):
            import contextlib
            import io
            sortie = io.StringIO()
            with contextlib.redirect_stdout(sortie):
                exec(code, {})
            st.markdown("Ce que le programme affiche :")
            st.code(sortie.getvalue(), language="text")
        c2.download_button("Télécharger le programme", code, file_name=fichier, mime="text/x-python",
                           key=f"dl_{fichier}")
        st.caption("Vous pouvez aussi le copier dans Capytale, Basthon ou Thonny pour le modifier.")



# ===========================================================================
# Interface
# ===========================================================================
st.title("Découvrir un réseau de neurones")
st.markdown("""
<style>
[class*="st-key-partage"] [data-testid="stColumn"] + [data-testid="stColumn"] {
    border-left: 1px solid #d0d0d0; padding-left: 1.5rem;
}
[class*="st-key-partage"] [data-testid="stColumn"] [data-testid="stColumn"] + [data-testid="stColumn"] {
    border-left: none; padding-left: 0;
}
[class*="st-key-figjury"] { border-left: 6px solid #2e86c1 !important; }
[class*="st-key-figplantes"] { border-left: 6px solid #229954 !important; }
</style>
""", unsafe_allow_html=True)


st.markdown(f"""
<div style='display:flex; gap:1rem; flex-wrap:wrap; margin-bottom:0.5rem'>
<div style='flex:1; min-width:260px; border-left:8px solid {SITUATION["jury"]["couleur"]};
 background:{SITUATION["jury"]["fond"]}; padding:0.7rem 1rem; border-radius:4px'>
<b style='color:{SITUATION["jury"]["couleur"]}'>Situation 1 – Le jury</b> (onglets 1 à 4)<br>
Décider si un candidat est admis à partir de ses notes d'écrit et d'oral.
<b>Un seul neurone suffit.</b></div>
<div style='flex:1; min-width:260px; border-left:8px solid {SITUATION["plantes"]["couleur"]};
 background:{SITUATION["plantes"]["fond"]}; padding:0.7rem 1rem; border-radius:4px'>
<b style='color:{SITUATION["plantes"]["couleur"]}'>Situation 2 – Les plantes</b> (onglet 5)<br>
Décider si une plante pousse bien à partir de la température et de l'humidité.
<b>Un seul neurone ne suffit plus : il faut un réseau.</b></div>
</div>
""", unsafe_allow_html=True)

o1, o2, o3, o4, o5 = st.tabs(["1. Jury : un neurone", "2. Jury : la sigmoïde", "3. Jury : l'erreur",
                              "4. Jury : apprendre", "5. Plantes : un réseau de neurones"])

# ------------------------------------------------------------------ Onglet 1
with o1:
    bandeau("jury")
    st.markdown("""
On considère 60 candidats fictifs à un examen. Chacun a une note d'écrit et une note d'oral. Un jury,
fictif lui aussi, a décidé qui est admis : sur le graphique, les ronds verts sont admis, les croix
rouges sont refusées.

Pour chaque candidat, on connaît donc la bonne réponse, appelée **étiquette** : $y = 1$ s'il est
admis, $y = 0$ s'il est refusé. C'est grâce à ces étiquettes que le neurone pourra apprendre : on comparera
sa réponse à l'étiquette de chaque candidat (onglet 3).

Le jury applique une règle secrète, qui dépend des deux notes. Comme tout jury humain, il ne
l'applique pas toujours de façon parfaitement mécanique.

Votre mission : construire une machine, un neurone, qui prenne les deux notes et réponde « admis »
ou « refusé » en se trompant le moins possible... et retrouver ainsi la règle secrète du jury.
""")
    zone_dessin = st.container()
    c_g, c_d = partage([1, 2], "0_1")
    with c_g:
        st.markdown("Le neurone ramène d'abord les notes entre 0 et 1 :")
        st.latex(r"x_1 = \frac{\text{écrit}}{20} \qquad x_2 = \frac{\text{oral}}{20}")
        st.markdown("Il calcule ensuite un nombre $z$ à l'aide de deux poids $w_1$, $w_2$ et d'un biais $b$ :")
        st.latex(r"z = w_1\,x_1 + w_2\,x_2 + b")
        st.markdown("Enfin, il transforme $z$ en une réponse entre 0 et 1 avec la fonction sigmoïde :")
        st.latex(r"\text{réponse} = \sigma(z) = \frac{1}{1 + e^{-z}}")
        st.markdown("Si la réponse dépasse 0,5, le neurone dit « admis ».")
        st.divider()
        w1 = st.slider("Poids w₁ (écrit)", -20.0, 20.0, 1.0, 0.5, key="w1")
        w2 = st.slider("Poids w₂ (oral)", -20.0, 20.0, 1.0, 0.5, key="w2")
        b = st.slider("Biais b", -20.0, 20.0, -1.0, 0.5, key="b")
        p = neurone(X_EXAMEN, w1, w2, b)
        st.metric("Bonnes réponses", f"{score(p, ADMIS) * 100:.0f} %")
    with c_d:
        figure(carte_examen(w1, w2, b), "graphique_1")
    with zone_dessin:
        figure(dessin_neurone(w1, w2, b), "dessin_neurone")

    with st.expander("Le calcul pour un candidat"):
        i = st.number_input("Numéro du candidat", 1, len(ECRIT), 1) - 1
        st.markdown(f"Candidat n° {i + 1} : **{fr(ECRIT[i], 1)}** à l'écrit et **{fr(ORAL[i], 1)}** à l'oral "
                    f"(notes sur 20). Étiquette : $y = {int(ADMIS[i])}$.")
        z = w1 * X_EXAMEN[i, 0] + w2 * X_EXAMEN[i, 1] + b
        st.latex(rf"x_1 = \frac{{{frl(ECRIT[i], 1)}}}{{20}} = {frl(X_EXAMEN[i, 0], 3)} \qquad "
                 rf"x_2 = \frac{{{frl(ORAL[i], 1)}}}{{20}} = {frl(X_EXAMEN[i, 1], 3)}")
        st.latex(rf"z = {frl(w1, 1)} \times {frl(X_EXAMEN[i, 0], 3)} + {frl(w2, 1)} \times "
                 rf"{frl(X_EXAMEN[i, 1], 3)} + ({frl(b, 1)}) = {frl(z, 3)}")
        st.latex(rf"\sigma(z) = {frl(sigmoide(z), 3)}")
        rep = sigmoide(z)
        verdict = "admis" if rep > 0.5 else "refusé"
        comparaison = ">" if rep > 0.5 else "≤"
        vrai = "admis" if ADMIS[i] == 1 else "refusé"
        st.markdown(f"Réponse du neurone : {fr(rep, 3)} {comparaison} 0,5, donc le neurone dit « {verdict} ».  \n"
                    f"Décision du jury : « {vrai} ».  \n"
                    + ("C'est une bonne réponse du neurone." if verdict == vrai
                       else "Le neurone se trompe pour ce candidat."))

    with st.expander("Défis"):
        st.markdown("""
1. Trouvez des réglages qui donnent au moins 90 % de bonnes réponses.
2. Que se passe-t-il quand on augmente $w_1$ ? Quand on augmente $b$ ?
3. La frontière est une droite. Écrivez son équation en fonction de $w_1$, $w_2$ et $b$.
4. Le jury donne-t-il plus d'importance à l'écrit ou à l'oral ? Comment le voir sur vos réglages ?
""")
    bloc_programme(
        PROGRAMME_1.replace("«W1»", nombre(w1)).replace("«W2»", nombre(w2)).replace("«B»", nombre(b)),
        "onglet1_un_neurone.py",
        "Voici le neurone de cet onglet, écrit en Python. Le programme reprend vos réglages actuels. "
        "Avec numpy, un calcul sur un tableau se fait sur toutes ses cases d'un coup : une seule ligne "
        "calcule la réponse du neurone pour les 60 candidats.")

# ------------------------------------------------------------------ Onglet 2
with o2:
    bandeau("jury")
    c_g, c_d = partage(2, "1_1")
    with c_g:
        st.markdown("La fonction sigmoïde transforme n'importe quel nombre $z$ en un nombre entre 0 et 1.")
        st.latex(r"\sigma(z) = \frac{1}{1 + e^{-z}}")
        z0 = st.slider("Valeur de z", -8.0, 8.0, 0.0, 0.1)
        zz = np.linspace(-8, 8, 400)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=zz, y=sigmoide(zz), mode="lines", line=dict(width=3), name="σ(z)"))
        fig.add_trace(go.Scatter(x=[z0], y=[sigmoide(z0)], mode="markers",
                                 marker=dict(size=13, color="black"), name="point choisi"))
        fig.add_hline(y=0.5, line=dict(color="grey", dash="dot"))
        fig.update_layout(height=460, xaxis_title="z", yaxis_title="σ(z)", showlegend=False, margin=dict(t=90),
                          title=titre("La fonction sigmoïde",
                                      "Le point noir correspond à la valeur de z choisie avec le curseur.<br>"
                                      "Pointillés : la hauteur 0,5, atteinte pour z = 0."))
        figure(fig, "graphique_2")
        st.markdown(f"σ({fr(z0, 1)}) = {fr(sigmoide(z0), 3)}")
    with c_d:
        st.markdown("#### Même frontière, plus ou moins sûr de lui")
        st.markdown("""
On part des réglages $w_1$, $w_2$ et $b$ choisis dans l'onglet 1. On choisit un nombre $k > 0$
et on remplace chaque réglage par ce réglage multiplié par $k$ :
""")
        st.latex(r"w_1' = k\,w_1 \qquad w_2' = k\,w_2 \qquad b' = k\,b")
        k = st.select_slider("Valeur de k", [0.25, 0.5, 1, 2, 5, 10], value=1)
        w1, w2, b = st.session_state["w1"], st.session_state["w2"], st.session_state["b"]
        st.latex(rf"w_1' = {frl(k, 2 if k < 1 else 0)} \times {frl(w1, 1)} = {frl(k * w1, 2)} \qquad "
                 rf"w_2' = {frl(k, 2 if k < 1 else 0)} \times {frl(w2, 1)} = {frl(k * w2, 2)}")
        st.latex(rf"b' = {frl(k, 2 if k < 1 else 0)} \times ({frl(b, 1)}) = {frl(k * b, 2)}")
        st.markdown("""
Le neurone calcule alors $z' = w_1' x_1 + w_2' x_2 + b' = k\\,(w_1 x_1 + w_2 x_2 + b) = k\\,z$ :
chaque nombre $z$ est multiplié par $k$, puis passe dans la sigmoïde.
""")
        figure(carte_examen(k * w1, k * w2, k * b, "Le neurone avec les réglages multipliés par k",
                                     LECTURE_CARTE + "<br>Comparez la largeur de la zone pâle autour des pointillés "
                                     "quand k change."),
               "graphique_3")
        p_k = neurone(X_EXAMEN, k * w1, k * w2, k * b)
        m1, m2 = st.columns(2)
        m1.metric("Bonnes réponses", f"{100 * score(p_k, ADMIS):.0f} %".replace(".", ","))
        m2.metric("Coût C (onglet 3)", fr(cout(p_k, ADMIS), 3))
        st.caption("Changez k : le pourcentage de bonnes réponses ne bouge pas, le coût si.")
    with st.expander("Questions"):
        st.markdown("""
1. Quelles sont les limites de $\\sigma(z)$ quand $z$ tend vers $+\\infty$ et vers $-\\infty$ ?
2. Pour quelle valeur de $z$ a-t-on $\\sigma(z) = 0{,}5$ ? Pourquoi la frontière correspond-elle à $z = 0$ ?
3. Étudiez le sens de variation de $\\sigma$. Calculez $\\sigma'(z)$ et montrez que $\\sigma'(z) = \\sigma(z)\\,(1 - \\sigma(z))$.
4. Quand on multiplie les réglages par $k$, la frontière bouge-t-elle ? Qu'est-ce qui change ?
""")
    with st.expander("Aller plus loin"):
        st.markdown("""
**À quoi sert la multiplication par $k$ ?**

- La frontière ne bouge pas : le neurone prend **les mêmes décisions**, et le pourcentage de bonnes
  réponses reste le même. Ce qui change, c'est sa **confiance**. Quand on augmente $k$, chaque réponse
  s'éloigne de 0,5 : elle se rapproche de 1 du côté « admis » et de 0 du côté « refusé ». Le neurone
  devient plus sûr de lui. Quand on diminue $k$, les réponses se rapprochent de 0,5 : il hésite davantage.
  Seuls les candidats situés exactement sur la frontière gardent la réponse 0,5. Plus un candidat est
  loin de la frontière, plus sa réponse est nette.
- Le pourcentage de bonnes réponses ne voit pas cette différence, le coût la voit. C'est pour cela
  que, dans l'onglet 3, on mesure l'erreur avec le coût : il récompense un neurone qui a raison avec assurance.
- Être trop sûr de soi coûte cher aussi. Essayez $k = 5$ puis $k = 10$ avec les réglages 12, 8 et −10 :
  le coût finit par remonter, à cause des candidats proches de la frontière sur lesquels le neurone se
  trompe avec assurance.
- Vous retrouverez cette idée dans l'onglet 4 : à la fin de l'apprentissage, le neurone ne déplace
  presque plus sa frontière, il devient surtout plus sûr de lui.
""")
    bloc_programme(PROGRAMME_2, "onglet2_sigmoide.py",
                   "Le programme affiche un tableau de valeurs de σ, puis vérifie la formule "
                   "σ'(z) = σ(z)(1 − σ(z)) en la comparant à un taux d'accroissement.")

# ------------------------------------------------------------------ Onglet 3
with o3:
    bandeau("jury")
    w1, w2, b = st.session_state["w1"], st.session_state["w2"], st.session_state["b"]
    p = neurone(X_EXAMEN, w1, w2, b)
    st.markdown("""
Pour qu'une machine puisse s'améliorer, il faut d'abord mesurer à quel point elle se trompe.
Pour chaque candidat, on compare la réponse du neurone (entre 0 et 1) à son étiquette $y$
($y = 1$ pour admis, $y = 0$ pour refusé), et on élève l'écart au carré. Le coût est la moyenne de ces carrés :
""")
    st.latex(r"C = \frac{1}{n} \sum_{i=1}^{n} \left(\text{réponse}_i - y_i\right)^2")
    c_g, c_d = partage([1, 1], "2_1")
    with c_g:
        st.markdown("Les cinq premiers candidats, avec les réglages de l'onglet 1 :")
        lignes = ("| Candidat | Écrit | Oral | Réponse du neurone | Étiquette $y$ (1 = admis, 0 = refusé) "
                  "| Écart au carré |\n|---|---|---|---|---|---|\n")
        for i in range(5):
            lignes += (f"| {i + 1} | {fr(ECRIT[i], 1)} | {fr(ORAL[i], 1)} | {fr(p[i], 3)} | "
                       f"{int(ADMIS[i])} | {fr((p[i] - ADMIS[i]) ** 2, 3)} |\n")
        st.markdown(lignes)
        st.metric("Coût sur les 60 candidats", fr(cout(p, ADMIS), 3))
    with c_d:
        st.markdown("""
Comment le coût dépend-il du poids $w_1$ ? Le coût dépend de trois nombres, $w_1$, $w_2$ et $b$.
On bloque $w_2$ et $b$ aux valeurs choisies dans l'onglet 1 : il ne reste plus qu'un nombre qui change,
$w_1$. À chaque valeur de $w_1$ correspond alors un coût, que l'on note $C(w_1)$.
On trace ci-dessous la courbe de $C$ pour $w_1$ entre −20 et 20.
""")
        ww = np.linspace(-20, 20, 401)
        cc = [cout(neurone(X_EXAMEN, v, w2, b), ADMIS) for v in ww]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ww, y=cc, mode="lines", line=dict(width=3), name="coût"))
        fig.add_trace(go.Scatter(x=[w1], y=[cout(p, ADMIS)], mode="markers",
                                 marker=dict(size=13, color="black"), name="réglage actuel"))
        fig.update_layout(height=480, xaxis_title="w₁", yaxis_title="coût C", showlegend=False, margin=dict(t=110),
                          title=titre("Le coût en fonction de w₁",
                                      f"w₂ = {fr(w2, 1)} et b = {fr(b, 1)} restent fixés (valeurs de l'onglet 1).<br>"
                                      "Chaque point de la courbe : le coût obtenu avec cette valeur de w₁.<br>"
                                      "Point noir : votre réglage actuel de w₁."))
        figure(fig, "graphique_4")
    with st.expander("Questions"):
        st.markdown("""
1. Pourquoi élève-t-on les écarts au carré au lieu de simplement les additionner ?
2. Que vaudrait le coût d'un neurone parfait ?
3. Sur la courbe, pour quelle valeur de $w_1$ le coût est-il le plus petit ? Que vaut la dérivée en ce point ?
4. Changez $w_2$ ou $b$ dans l'onglet 1 : la courbe change-t-elle ? Le meilleur $w_1$ aussi ?
""")
    bloc_programme(
        PROGRAMME_3.replace("«W1»", nombre(w1)).replace("«W2»", nombre(w2)).replace("«B»", nombre(b)),
        "onglet3_cout.py",
        "Le programme calcule le coût avec vos réglages, puis essaie 401 valeurs de $w_1$ et garde celle "
        "qui donne le plus petit coût : c'est ce que montre la courbe de cet onglet.")

# ------------------------------------------------------------------ Onglet 4
with o4:
    bandeau("jury")
    if "gd" not in st.session_state:
        st.session_state["gd"] = dict(w1=0.0, w2=0.0, b=0.0, historique=[])

    st.markdown("""
Dans l'onglet 3, on a mesuré les erreurs du neurone par un nombre, le coût $C$. Plus $C$ est petit, mieux
le neurone répond. Le coût dépend des trois réglages $w_1$, $w_2$ et $b$. Apprendre, c'est donc résoudre
un **problème de minimisation** :
""")
    st.latex(r"\text{trouver } w_1,\ w_2,\ b \text{ pour lesquels } C(w_1, w_2, b) \text{ est le plus petit possible.}")
    st.markdown("""
Pourquoi ne pas essayer toutes les possibilités ? Avec les curseurs de l'onglet 1, chaque réglage peut
prendre 81 valeurs, de −20 à 20 par pas de 0,5. Cela fait déjà 81 × 81 × 81 = 531 441 combinaisons.
Un vrai réseau de neurones a des milliers, voire des millions de réglages : il est impossible de tout
essayer. Il faut une méthode plus maligne, qui utilise la dérivée.
""")

    # ---------------------------------------------------------------- Étape 1 : un seul réglage
    st.subheader("Étape 1. Avec un seul réglage")
    w2f, bf = st.session_state["w2"], st.session_state["b"]
    st.markdown(f"""
Le coût dépend de trois nombres : $w_1$, $w_2$ et $b$. Pour commencer plus simplement, on bloque
$w_2$ et $b$ aux valeurs choisies dans l'onglet 1 : $w_2 = {frl(w2f, 1)}$ et $b = {frl(bf, 1)}$.
On ne fait plus varier que $w_1$ : à chaque valeur de $w_1$ correspond un coût, que l'on note $C(w_1)$.
On peut tracer la courbe de $C$ et étudier ses variations à l'aide de sa dérivée $C'(w_1)$.

On cherche la valeur de $w_1$ qui rend $C(w_1)$ le plus petit possible, sans connaître la courbe à
l'avance : on part d'une valeur de $w_1$ et on avance pas à pas.

Vous savez lire le sens de variation sur le signe de la dérivée :

- si $C'(w_1) > 0$, la fonction est croissante : pour descendre, il faut **diminuer** $w_1$ (aller à gauche) ;
- si $C'(w_1) < 0$, la fonction est décroissante : il faut **augmenter** $w_1$ (aller à droite) ;
- si $C'(w_1) = 0$, on est peut-être au minimum : on ne bouge plus.

Une seule formule fait les trois à la fois :
""")
    st.latex(r"w_1 \leftarrow w_1 - \eta \, C'(w_1)")
    st.markdown("""
Le signe moins envoie toujours $w_1$ du côté où le coût diminue. Plus la pente est forte, plus le pas
est grand. Le nombre $\\eta > 0$, choisi à l'avance, s'appelle le **pas d'apprentissage**.
""")

    def derivee_w1(v):
        return gradient_neurone(X_EXAMEN, ADMIS, v, w2f, bf)[0]

    def cout_w1(v):
        return cout(neurone(X_EXAMEN, v, w2f, bf), ADMIS)

    c_g1, c_d1 = partage([1, 2], "4_1")
    with c_g1:
        depart = st.slider("Valeur de départ de w₁", -15.0, 15.0, 0.0, 0.5, key="depart1")
        eta1 = st.select_slider("Pas d'apprentissage η", [1, 5, 10, 30, 100], value=10, key="eta1")
        cle1 = (depart, eta1, w2f, bf)
        if st.session_state.get("cle_gd1") != cle1:
            st.session_state.update(gd1=[depart], cle_gd1=cle1)
        a1, a2, a3 = st.columns(3)
        n1 = 0
        if a1.button("1 pas", key="pas1"):
            n1 = 1
        if a2.button("10 pas", key="pas10"):
            n1 = 10
        if a3.button("Recommencer", key="raz1"):
            st.session_state["gd1"] = [depart]
        chemin = st.session_state["gd1"]
        for _ in range(n1):
            chemin.append(chemin[-1] - eta1 * derivee_w1(chemin[-1]))
        wc = chemin[-1]
        st.markdown(f"Pas effectués : {len(chemin) - 1}")
        st.markdown(f"$w_1 = {frl(wc, 2)}$  \n$C(w_1) = {frl(cout_w1(wc), 3)}$  \n"
                    f"$C'(w_1) = {frl(derivee_w1(wc), 4)}$")
        if len(chemin) > 1:
            st.markdown("Les derniers pas :")
            lignes = "| Pas | $w_1$ avant | $C'(w_1)$ | $w_1$ après |\n|---|---|---|---|\n"
            for k in range(max(1, len(chemin) - 5), len(chemin)):
                lignes += (f"| {k} | {fr(chemin[k - 1], 2)} | {fr(derivee_w1(chemin[k - 1]), 4)} | "
                           f"{fr(chemin[k], 2)} |\n")
            st.markdown(lignes)
    with c_d1:
        ww = np.linspace(-20, 20, 401)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ww, y=[cout_w1(v) for v in ww], mode="lines", line=dict(width=3, color=BLEU),
                                 name="coût C(w₁)"))
        fig.add_trace(go.Scatter(x=chemin, y=[cout_w1(v) for v in chemin], mode="lines+markers",
                                 line=dict(color=ORANGE, width=1.5), marker=dict(size=8, color=ORANGE),
                                 name="les pas effectués"))
        pente = derivee_w1(wc)
        xt = np.array([wc - 4, wc + 4])
        fig.add_trace(go.Scatter(x=xt, y=cout_w1(wc) + pente * (xt - wc), mode="lines",
                                 line=dict(color="black", dash="dot"), name="tangente au point actuel"))
        fig.add_trace(go.Scatter(x=[wc], y=[cout_w1(wc)], mode="markers", marker=dict(size=14, color="black"),
                                 name="point actuel"))
        fig.update_layout(height=540, xaxis_title="w₁", yaxis_title="coût C", margin=dict(t=120),
                          xaxis=dict(range=[-20, 20]), legend=dict(orientation="h", y=-0.18),
                          title=titre("La descente pas à pas sur la courbe du coût",
                                      f"w₂ = {fr(w2f, 1)} et b = {fr(bf, 1)} restent fixés.<br>"
                                      "Points orange : les valeurs de w₁ visitées. Pointillés : la tangente, "
                                      "dont la pente est C'(w₁).<br>"
                                      "Le point noir descend la courbe vers le minimum."))
        figure(fig, "graphique_4_1")

    # ---------------------------------------------------------------- Encadré : minimum et dérivée nulle
    with st.container(border=True):
        st.markdown("#### Minimum et dérivée nulle")
        st.markdown("""
**Un rappel.** Si une fonction dérivable $f$ admet un minimum en un nombre $a$ (à l'intérieur de
l'intervalle d'étude), alors $f'(a) = 0$ : en bas de la cuvette, la tangente est horizontale.

**Pourquoi la descente s'arrête au bon endroit.** Dans la formule $w_1 \\leftarrow w_1 - \\eta\\,C'(w_1)$,
si $C'(w_1) = 0$, on obtient $w_1 \\leftarrow w_1$ : la valeur ne bouge plus. La descente s'arrête donc
exactement là où la dérivée s'annule, et le minimum fait partie de ces points.

**Attention, la réciproque est fausse.** Une dérivée nulle, ou presque nulle, ne veut pas dire que l'on est au minimum :

- ce peut être un minimum seulement local : un autre creux, plus profond, existe ailleurs (vous le verrez dans l'onglet 5) ;
- ce peut être un maximum (la descente n'y va pas d'elle-même, car elle va toujours dans le sens où le coût diminue) ;
- quand la courbe est presque plate, $C'(w_1)$ est presque nul : les pas deviennent minuscules et la descente
  semble arrêtée, alors qu'on est encore loin du minimum. Essayez en partant de $w_1 = -15$.

**En résumé :** on cherche le minimum du coût. On sait qu'en ce minimum, $C'(w_1) = 0$, et la descente
s'arrête justement là où $C'$ s'annule. Il faut ensuite vérifier, sur la courbe ou avec le signe de $C'$
de part et d'autre, que l'on est bien arrivé à un minimum.
""")

    # ---------------------------------------------------------------- Étape 2 : les trois réglages
    st.divider()
    st.subheader("Étape 2. Avec les trois réglages en même temps")
    st.markdown("""
On applique la même idée à chacun des trois réglages, tous en même temps. Pour $w_1$, on fait comme à
l'étape 1 : on regarde comment varie le coût quand seul $w_1$ bouge, les deux autres restant fixés. Cette
dérivée s'appelle la **dérivée partielle** de $C$ par rapport à $w_1$ ; on la note $\\dfrac{\\partial C}{\\partial w_1}$.
On fait de même pour $w_2$ et pour $b$. C'est la **descente de gradient** :
""")
    st.latex(r"w_1 \leftarrow w_1 - \eta\,\frac{\partial C}{\partial w_1} \qquad "
             r"w_2 \leftarrow w_2 - \eta\,\frac{\partial C}{\partial w_2} \qquad "
             r"b \leftarrow b - \eta\,\frac{\partial C}{\partial b}")
    st.markdown("""
Imaginez un randonneur dans le brouillard qui veut descendre dans la vallée. Il ne voit pas le paysage,
mais il sent la pente sous ses pieds. À chaque pas, il avance dans le sens où ça descend le plus.

**Il faut bien partir de quelque part.** La méthode a besoin d'un point de départ. Ici, on part de
$w_1 = w_2 = b = 0$ (le neurone répond alors 0,5 pour tout le monde), ou des réglages que vous avez
choisis dans l'onglet 1. Le point de départ compte : la descente suit la pente à partir de lui et
peut s'arrêter dans un creux qui n'est pas le plus profond. Dans l'onglet 5, avec plusieurs neurones,
on tirera les poids de départ au hasard.
""")

    gd = st.session_state["gd"]
    c_g, c_d = partage([1, 2], "0_2")
    with c_g:
        pas = st.select_slider("Pas d'apprentissage η", [0.5, 1, 2, 5, 10, 20, 50, 100, 300], value=10)
        b1c, b2c, b3c, b4c = st.columns(4)
        nb = 0
        if b1c.button("1 pas"):
            nb = 1
        if b2c.button("10 pas"):
            nb = 10
        if b3c.button("100 pas"):
            nb = 100
        if b4c.button("1 000 pas"):
            nb = 1000
        r1, r2 = st.columns(2)
        if r1.button("Repartir de zéro"):
            gd.update(w1=0.0, w2=0.0, b=0.0, historique=[])
        if r2.button("Repartir de mes réglages"):
            gd.update(w1=st.session_state["w1"], w2=st.session_state["w2"],
                      b=st.session_state["b"], historique=[])
        if not gd["historique"]:
            gd["historique"].append(cout(neurone(X_EXAMEN, gd["w1"], gd["w2"], gd["b"]), ADMIS))
        for _ in range(nb):
            g1, g2, gb = gradient_neurone(X_EXAMEN, ADMIS, gd["w1"], gd["w2"], gd["b"])
            gd["w1"] -= pas * g1
            gd["w2"] -= pas * g2
            gd["b"] -= pas * gb
            gd["historique"].append(cout(neurone(X_EXAMEN, gd["w1"], gd["w2"], gd["b"]), ADMIS))

        p = neurone(X_EXAMEN, gd["w1"], gd["w2"], gd["b"])
        st.markdown(f"Nombre de pas effectués : {len(gd['historique']) - 1}")
        st.markdown(f"w₁ = {fr(gd['w1'])}  \nw₂ = {fr(gd['w2'])}  \nb = {fr(gd['b'])}")
        m1, m2 = st.columns(2)
        m1.metric("Coût", fr(gd["historique"][-1], 3))
        m2.metric("Bonnes réponses", f"{score(p, ADMIS) * 100:.0f} %")
        g1, g2, gb = gradient_neurone(X_EXAMEN, ADMIS, gd["w1"], gd["w2"], gd["b"])
        with st.expander("Les dérivées au point actuel"):
            st.latex(rf"\frac{{\partial C}}{{\partial w_1}} = {frl(g1, 4)} \qquad "
                     rf"\frac{{\partial C}}{{\partial w_2}} = {frl(g2, 4)} \qquad "
                     rf"\frac{{\partial C}}{{\partial b}} = {frl(gb, 4)}")
    with c_d:
        figure(carte_examen(gd["w1"], gd["w2"], gd["b"], "La réponse du neurone après les pas effectués"),
               "graphique_5")
        fig = go.Figure(go.Scatter(y=gd["historique"], mode="lines+markers", marker=dict(size=4)))
        fig.update_layout(height=320, xaxis_title="nombre de pas", yaxis_title="coût", margin=dict(t=80),
                          title=titre("L'évolution du coût",
                                      "Chaque point : le coût après ce nombre de pas. S'il baisse, le neurone apprend."))
        figure(fig, "graphique_6")
    with st.expander("Questions"):
        st.markdown("""
Étape 1

1. Partez de $w_1 = 0$ avec η = 10. Le premier pas va-t-il vers la droite ou vers la gauche ?
   Expliquez-le avec le signe de $C'(w_1)$.
2. Faites 10 pas plusieurs fois. Les pas deviennent-ils plus grands ou plus petits ? Pourquoi ?
3. Partez de $w_1 = -5$, puis de $w_1 = -15$. Pourquoi la descente est-elle si lente au début ? Regardez la forme de la courbe.
4. Partez de $w_1 = 0$ avec η = 100. Que se passe-t-il ?

Étape 2

5. Repartez de zéro avec η = 10 et faites 100 pas plusieurs fois. Comment évoluent le coût et la frontière ?
6. Recommencez avec η = 0,5 puis avec η = 300. Que remarquez-vous ? Quel pas choisiriez-vous ?
7. Repartez de zéro avec η = 10 et faites 1 000 pas. Notez $w_1$, $w_2$ et $b$.
    - a) Calculez $w_1 / w_2$. Le jury accorde-t-il plus d'importance à l'écrit ou à l'oral ? Combien de fois plus ?
    - b) Le neurone répond « admis » quand $w_1 \\times \\dfrac{\\text{écrit}}{20} + w_2 \\times \\dfrac{\\text{oral}}{20} + b > 0$.
      Divisez par $w_1 + w_2$, puis multipliez par 20 : écrivez la règle sous la forme
      « admis si $a \\times \\text{écrit} + c \\times \\text{oral} > s$ ».
    - c) Comparez avec la règle secrète du jury (encadré en bas de l'onglet).
    - d) Faites encore 1 000 pas. Les poids changent-ils ? Et la règle ? Expliquez-le avec l'onglet 2.
8. Pourquoi le neurone n'atteint-il jamais 100 % de bonnes réponses ?
""")
    bloc_programme(
        PROGRAMME_4.replace("«ETA»", nombre(pas)), "onglet4_descente_gradient.py",
        "Le programme fait 1 000 pas de descente de gradient en partant de zéro, avec le pas η choisi "
        "ci-dessus. Les dérivées se calculent avec la règle de dérivation d'une fonction composée : "
        "la réponse est σ(z), et z dépend de $w_1$, $w_2$ et $b$.")

    with st.expander("Après la question 7 d) : pourquoi les poids continuent-ils de grandir ?"):
        st.markdown("""
Entre 1 000 et 2 000 pas, $w_1$, $w_2$ et $b$ grandissent encore (par exemple de 17,9 ; 11,6 ; −14,7
à 22,4 ; 14,7 ; −18,6), mais le rapport $w_1 / w_2$ reste à peu près le même, et la règle aussi.
Les trois réglages sont presque multipliés par un même nombre $k$ : c'est la multiplication de l'onglet 2.
La frontière ne bouge presque plus ; le neurone devient surtout **plus sûr de lui**, ce qui fait encore
baisser le coût.
""")

    with st.expander("Révéler la règle secrète du jury"):
        st.markdown("""
Pour chaque candidat, le jury calcule la moyenne pondérée
""")
        st.latex(r"0{,}6 \times \text{écrit} + 0{,}4 \times \text{oral}")
        st.markdown("""
puis y ajoute un petit nombre tiré au hasard, en général compris entre −1 et 1 : c'est sa part
d'appréciation humaine. Le candidat est admis si le résultat atteint 10.

Loin de 10, le hasard ne change rien. Près de 10, il peut faire basculer la décision : c'est pourquoi
aucun réglage du neurone ne peut donner 100 % de bonnes réponses.

Remarque : la règle « admis si $0{,}6 \\times \\text{écrit} + 0{,}4 \\times \\text{oral} \\geq 10$ »
correspond, pour le neurone, aux réglages $w_1 = 12$, $w_2 = 8$, $b = -10$, et à tous leurs multiples par un même nombre positif.
Vérifiez-le !
""")

# ------------------------------------------------------------------ Onglet 5
with o5:
    bandeau("plantes")
    st.markdown(f"""
<div style='border:2px solid {SITUATION["plantes"]["couleur"]}; border-radius:6px; padding:0.7rem 1rem;
 margin-bottom:1rem'>
<b>Pourquoi changer d'exemple ?</b>
<ul style='margin-bottom:0'>
<li>Pour le jury, une droite sépare les admis des refusés : un seul neurone suffit.</li>
<li>Pour les plantes, celles qui poussent bien (ronds verts) se trouvent dans une zone : ni trop froid,
ni trop chaud, et assez humide. Sur le graphique, cette zone a des croix rouges à gauche (trop froid),
à droite (trop chaud) et en bas (trop sec). Une droite coupe le plan en deux morceaux seulement : elle
ne peut pas isoler cette zone.</li>
<li>Il faut donc combiner plusieurs neurones : c'est un <b>réseau de neurones</b>.</li>
</ul></div>
""", unsafe_allow_html=True)
    st.markdown("""
On considère 200 plantes fictives. Pour chacune, on connaît la température et l'humidité de l'air, et si
elle pousse bien (rond vert) ou mal (croix rouge). Le but : construire un réseau qui, à partir de la
température et de l'humidité, prévoit si une plante va bien pousser.

Comme pour les candidats, chaque plante a une **étiquette**, la bonne réponse : $y = 1$ si elle pousse
bien, $y = 0$ sinon. Pendant l'entraînement, on compare la réponse du réseau à l'étiquette de chaque
plante : c'est ce que mesure le coût $C = \\dfrac{1}{n} \\sum \\left(\\text{réponse}_i - y_i\\right)^2$.
Ici, les données sont fictives : les étiquettes ont été fabriquées par une règle que le réseau ne
connaît pas (vous pourrez la découvrir en bas de l'onglet). Dans la réalité, elles viendraient
d'observations sur de vraies plantes.
""")
    n_bien = int(POUSSE.sum())
    st.markdown(f"Parmi les {len(POUSSE)} plantes, **{n_bien} poussent bien** ($y = 1$) et "
                f"**{len(POUSSE) - n_bien} poussent mal** ($y = 0$).")

    # ---------------------------------------------------------------- Étape 1
    st.subheader("Étape 1. Un seul neurone ne suffit pas")
    st.markdown("""
Dans l'onglet 1, un neurone séparait les candidats admis des refusés par une **droite** : d'un côté il
répond « admis », de l'autre « refusé ». Un neurone seul ne sait faire que cela.

Regardez où se trouvent les ronds verts sur la figure plus bas : ils sont regroupés dans une zone
entourée de croix rouges sur trois côtés (à gauche, à droite et en bas). Une seule droite ne peut pas
isoler une telle zone : il en faut plusieurs.
""")

    # ---------------------------------------------------------------- Étape 2
    st.subheader("Étape 2. L'idée : plusieurs neurones, puis un neurone qui combine")
    st.markdown("""
On place plusieurs neurones côte à côte : c'est la **couche cachée**. Chaque neurone caché est un neurone
comme celui de l'onglet 1. Il reçoit la température et l'humidité, ramenées entre 0 et 1
($x_1$ = température / 40 et $x_2$ = humidité / 100), et trace sa propre droite.
Le neurone caché numéro $j$ calcule :
""")
    st.latex(r"a_j = \sigma\left(w_{j1}\,x_1 + w_{j2}\,x_2 + b_j\right)")
    st.markdown("""
Sa réponse $a_j$ est proche de 1 d'un côté de sa droite, proche de 0 de l'autre.

Un dernier neurone, le **neurone de sortie**, ne regarde plus la température et l'humidité : il reçoit
les réponses $a_1, a_2, \\ldots$ des neurones cachés et les combine avec ses propres poids $v_j$ et son biais $c$ :
""")
    st.latex(r"\text{réponse} = \sigma\left(v_1\,a_1 + v_2\,a_2 + \cdots + v_h\,a_h + c\right)")
    st.markdown("""
Par exemple, avec trois neurones cachés, on peut imaginer qu'un neurone répond 1 quand il fait assez
chaud, un autre quand il ne fait pas trop chaud, un troisième quand l'air est assez humide. Le neurone
de sortie répond « pousse bien » quand les trois répondent 1 en même temps. Personne ne lui dit de
faire ainsi : c'est l'entraînement qui va trouver ces réglages.
""")

    # ---------------------------------------------------------------- Étape 3
    st.divider()
    st.subheader("Étape 3. Construire et entraîner le réseau")
    zone_reseau = st.container()
    c_g, c_d = partage([1, 2], "0_3")
    with c_g:
        h = st.slider("Nombre de neurones cachés", 1, 6, 1)
        n_reglages = 2 * h + h + h + 1
        st.markdown(f"""
Nombre de réglages :
{2 * h} poids et {h} biais pour la couche cachée, {h} poids et 1 biais pour la sortie,
soit **{n_reglages} réglages**.
""")
        pas5 = st.select_slider("Pas d'apprentissage η", [1, 2, 5, 10, 20, 50], value=10, key="pas5")
        zero = st.checkbox("Partir de poids tous égaux à 0", value=False, key="zero5")
        st.markdown("**Les poids de départ.** Avant d'apprendre, le réseau doit bien commencer quelque part"
                    " : ses poids sont d'abord choisis au hasard (ce sont ceux du schéma en haut, avant "
                    "tout entraînement). Ce bouton refait ce tirage au hasard : le réseau repart alors d'un "
                    "autre point de départ.")
        if "tirage5" not in st.session_state:
            st.session_state["tirage5"] = 0
        if st.button("Tirer d'autres poids de départ au hasard", disabled=zero):
            st.session_state["tirage5"] += 1
        graine = st.session_state["tirage5"]
        if not zero:
            st.caption(f"Tirage n° {graine + 1}")
        cle = (h, graine, zero)
        if st.session_state.get("cle_reseau") != cle:
            st.session_state["reseau"] = init_reseau(h, graine, zero)
            st.session_state["histo5"] = []
            st.session_state["cle_reseau"] = cle
        R = st.session_state["reseau"]
        e1, e2 = st.columns(2)
        nb = 0
        if e1.button("Entraîner (1 000 itérations)"):
            nb = 1000
        if e2.button("Recommencer"):
            st.session_state["reseau"] = R = init_reseau(h, graine, zero)
            st.session_state["histo5"] = []
        histo = st.session_state["histo5"]
        if not histo:
            histo.append(cout(propager(R, X_PLANTES)[1], POUSSE))
        for _ in range(nb // 100):
            entrainer(R, X_PLANTES, POUSSE, pas5, 100)
            histo.append(cout(propager(R, X_PLANTES)[1], POUSSE))
        A, p = propager(R, X_PLANTES)
        st.markdown(f"Itérations effectuées : {(len(histo) - 1) * 100}")
        m1, m2 = st.columns(2)
        m1.metric("Coût", fr(histo[-1], 3))
        m2.metric("Bonnes réponses", f"{score(p, POUSSE) * 100:.0f} %")
        voir_droites = st.checkbox("Afficher les droites des neurones cachés", value=True)

    with c_d:
        gt = np.linspace(0, 40, 121)
        gh = np.linspace(0, 100, 121)
        TT, HH = np.meshgrid(gt, gh)
        grille = np.c_[TT.ravel() / 40, HH.ravel() / 100]
        A_grille, P = propager(R, grille)
        P = P.reshape(TT.shape)
        fig = go.Figure()
        fig.add_trace(go.Heatmap(x=gt, y=gh, z=P, colorscale=ECHELLE, zmin=0, zmax=1, opacity=0.8,
                                 colorbar=dict(title="réponse<br>du réseau"), hoverinfo="skip"))
        if voir_droites:
            for j in range(h):
                xs, ys = droite_neurone(R, j)
                if xs is not None:
                    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=f"neurone caché {j + 1}",
                                             line=dict(dash="dot", width=2, color=COULEURS_N[j])))
        for val, nom, coul, symb in [(1, "pousse bien", VERT, "circle"), (0, "pousse mal", ROUGE, "x")]:
            m = POUSSE == val
            fig.add_trace(go.Scatter(x=TEMP[m], y=HUM[m], mode="markers", name=nom,
                                     marker=dict(color=coul, size=7, symbol=symb,
                                                 line=dict(width=1, color="black"))))
        fig.update_layout(height=580, xaxis=dict(title="température (°C)", range=[0, 40]),
                          yaxis=dict(title="humidité (%)", range=[0, 100]), margin=dict(t=100),
                          title=titre("Les 200 plantes et la réponse du réseau",
                                      "Fond vert : le réseau répond « pousse bien ». Fond rouge : « pousse mal ».<br>"
                                      "Pointillés de couleur : la droite tracée par chaque neurone caché."),
                          legend=dict(orientation="h", y=-0.15))
        figure(fig, "graphique_7")
        fig2 = go.Figure(go.Scatter(x=np.arange(len(histo)) * 100, y=histo, mode="lines"))
        fig2.update_layout(height=300, xaxis_title="itérations", yaxis_title="coût", margin=dict(t=80),
                           title=titre("L'évolution du coût", "Le coût est calculé toutes les 100 itérations."))
        figure(fig2, "graphique_8")

    with zone_reseau:
        figure(dessin_reseau(R), "dessin_reseau")

    st.markdown(f"""
**Comment le réseau apprend.** C'est la descente de gradient de l'onglet 4, appliquée à ses
{n_reglages} réglages en même temps : à chaque itération, chaque réglage bouge un peu dans le sens où le
coût diminue. Pour calculer les dérivées, on part de l'erreur à la sortie et on remonte vers les entrées,
en dérivant des fonctions composées : c'est la **rétropropagation**.

**Pourquoi tirer les poids de départ au hasard ?** Cochez « Partir de poids tous égaux à 0 » et
entraînez avec 3 neurones : tous les neurones cachés font alors le même calcul, reçoivent les mêmes
corrections et restent identiques. Ils tracent tous la même droite, et le réseau ne fait pas mieux
qu'un seul neurone. Le hasard sert à les rendre différents dès le départ. Mais le point de départ
compte : selon le tirage, la descente peut s'arrêter dans un creux qui n'est pas le plus profond.
""")

    # ---------------------------------------------------------------- Étape 4
    st.divider()
    st.subheader("Étape 4. Suivre le calcul pour une plante")
    c_p1, c_p2 = partage([1, 2], "5_5")
    with c_p1:
        t_pl = st.slider("Température (°C)", 0.0, 40.0, 22.0, 0.5, key="t_pl")
        h_pl = st.slider("Humidité (%)", 0.0, 100.0, 60.0, 1.0, key="h_pl")
    x1p, x2p = t_pl / 40, h_pl / 100
    zc = R["W1"] @ np.array([x1p, x2p]) + R["b1"]
    ac = sigmoide(zc)
    zs = float(R["W2"] @ ac + R["b2"])
    ps = float(sigmoide(zs))
    with c_p2:
        st.markdown(f"1. Les entrées : $x_1 = {frl(t_pl, 1)} / 40 = {frl(x1p, 3)}$ et "
                    f"$x_2 = {frl(h_pl, 0)} / 100 = {frl(x2p, 2)}$.")
        st.markdown("2. Chaque neurone caché calcule sa somme pondérée, puis applique σ :")
        lignes = "| Neurone | Calcul de $z_j = w_{j1} x_1 + w_{j2} x_2 + b_j$ | $a_j = \\sigma(z_j)$ |\n|---|---|---|\n"
        for j in range(h):
            w_a, w_b = R["W1"][j]
            lignes += (f"| {j + 1} | ${frl(w_a, 2)} \\times {frl(x1p, 3)} + ({frl(w_b, 2)}) \\times {frl(x2p, 2)} "
                       f"+ ({frl(R['b1'][j], 2)}) = {frl(zc[j], 2)}$ | ${frl(ac[j], 3)}$ |\n")
        st.markdown(lignes)
        somme = " + ".join(f"({frl(R['W2'][j], 2)}) \\times {frl(ac[j], 3)}" for j in range(h))
        st.markdown(f"3. Le neurone de sortie combine ces réponses : "
                    f"$z = {somme} + ({frl(R['b2'], 2)}) = {frl(zs, 2)}$.")
        st.markdown(f"4. Réponse du réseau : $\\sigma({frl(zs, 2)}) = {frl(ps, 3)}$, donc **« "
                    f"{'pousse bien' if ps > 0.5 else 'pousse mal'} »**.")

    with st.expander("Le calcul avec des matrices (maths expertes)"):
        st.markdown("Les calculs de l'étape 4 s'écrivent avec des matrices. Si $x$ est le vecteur des deux entrées :")
        st.latex(r"a = \sigma\left(W_1\, x + b_1\right) \qquad \text{puis} \qquad "
                 r"\text{réponse} = \sigma\left(W_2\, a + b_2\right)")
        st.latex(r"W_1 = " + matrice_latex(R["W1"]) + r"\qquad b_1 = " + matrice_latex(R["b1"].reshape(-1, 1)))
        st.latex(r"W_2 = " + matrice_latex(R["W2"].reshape(1, -1)) + rf"\qquad b_2 = {frl(R['b2'])}")
        st.markdown("La ligne $j$ de $W_1$ contient les poids $w_{j1}, w_{j2}$ du neurone caché $j$ ; "
                    "$W_2$ contient les poids $v_1, \\ldots, v_h$ et $b_2 = c$. "
                    "Ici, $\\sigma$ s'applique à chaque coordonnée du vecteur.")

    with st.expander("Questions"):
        st.markdown("""
Étape 3

1. Avec 1 neurone caché, entraînez le réseau (3 000 itérations). Quel pourcentage de bonnes réponses
   obtenez-vous ? Quelle proportion des plantes poussent mal ? Que fait le réseau ?
2. Recommencez avec 2, 3, puis 4 neurones cachés. Combien en faut-il pour bien séparer les plantes ? Pourquoi ce nombre ?
3. Avec 3 neurones, cochez « Partir de poids tous égaux à 0 » et entraînez. Que remarquez-vous sur les
   droites ? Expliquez pourquoi on tire les poids de départ au hasard.
4. Avec 3 neurones, entraînez le réseau, puis cliquez sur « Tirer d'autres poids de départ au hasard » et
   recommencez, trois ou quatre fois. Obtenez-vous toujours 100 % ? Faites le lien avec l'onglet 4.
5. Combien le réseau a-t-il de réglages avec 3 neurones cachés ? Avec $h$ neurones cachés ?

Étape 4

6. Suivez le calcul pour une plante à 22 °C et 60 % d'humidité, puis à 35 °C et 60 %.
   Quelle réponse de neurone caché change le plus ? Pourquoi ?
""")
    with st.expander("Révéler la règle des plantes"):
        st.markdown("""
Une plante pousse bien si la température est comprise entre 15 °C et 30 °C **et** si l'humidité est
d'au moins 40 %. La zone verte est donc limitée par trois droites : $T = 15$, $T = 30$ et
humidité $= 40$. C'est pourquoi il faut au moins trois neurones cachés.
""")
    bloc_programme(
        PROGRAMME_5.replace("«H»", str(h)).replace("«GRAINE»", str(int(graine))).replace("«ETA»", nombre(pas5)),
        "onglet5_couche_cachee.py",
        "Le programme construit le réseau choisi ci-dessus (même nombre de neurones cachés, même tirage "
        "des poids de départ, même pas) et l'entraîne pendant 3 000 itérations. Les produits de matrices "
        "(le symbole @) calculent d'un coup les réponses de toutes les plantes. Le calcul des dérivées "
        "s'appelle la rétropropagation : on dérive en chaîne, de la sortie vers les entrées.")

# ------------------------------------------------------------------ Pour aller plus loin
st.divider()
st.markdown("""
Pour aller plus loin, vous pouvez lire le livre
[Deepmath : mathématiques des réseaux de neurones](https://exo7.emath.fr/cours/livre-deepmath.pdf)
d'Arnaud Bodin et François Recher (collection Exo7, en accès libre), en particulier :

- le chapitre 5, « Réseau de neurones » (onglets 1, 2 et 5) ;
- le chapitre 7, « Gradient » (onglet 3) ;
- le chapitre 8, « Descente de gradient » (onglet 4) ;
- le chapitre 9, « Rétropropagation » (comment le réseau de l'onglet 5 calcule ses dérivées).
""")

signature()
