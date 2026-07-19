"""
=====================================================================================
  APP STREAMLIT — QUI GAGNERA LA COUPE DU MONDE 2026 ?
=====================================================================================
Pipeline : charger les données → préparer les features → entraîner un RandomForest
           → prédire / simuler un tournoi, dans une interface web moderne.

Pour lancer l'app :
    streamlit run app.py
=====================================================================================
"""

import html as html_lib
import urllib.request
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils import FLAGS, ROUND_NAMES, add_recent_form, get_current_form, load_results

# ─────────────────────────────────────────────
# 1. CONFIG PAGE  (doit être le 1er appel Streamlit)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Coupe du Monde 2026 — Prédictions ML",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DEFAULT_ROUND_OF_32 = [
    ("Spain", "Greece"),
    ("Denmark", "Ecuador"),
    ("Argentina", "Egypt"),
    ("Netherlands", "Poland"),
    ("France", "Nigeria"),
    ("Croatia", "South Korea"),
    ("England", "Canada"),
    ("Italy", "Senegal"),
    ("Portugal", "Australia"),
    ("Belgium", "Turkey"),
    ("Brazil", "Ghana"),
    ("Uruguay", "Switzerland"),
    ("Morocco", "Serbia"),
    ("Mexico", "Austria"),
    ("Germany", "Colombia"),
    ("Japan", "United States"),
]

FEATURES = [
    "diff_avg_points",
    "diff_avg_goals_scored",
    "diff_avg_goals_conceded",
    "is_neutral",
    "is_friendly",
]

DATA_URL = (
    "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
)


# ─────────────────────────────────────────────
# 2. THÈME & STYLE CSS
# ─────────────────────────────────────────────
# Palette "terrain en soirée" :
#   fond    : #111827 (gris-bleu profond, beaucoup plus lisible qu'un noir pur)
#   surface : #1E293B  /  #273549
#   accent  : #FBBF24  (ambre doré — le trophée)
#   succès  : #34D399  (vert menthe — la pelouse)
#   texte   : #F1F5F9  /  #94A3B8

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Bebas+Neue&display=swap');

/* ── Fond général ── */
.stApp {
    background: linear-gradient(160deg, #0F1B2D 0%, #111827 60%, #0D1821 100%);
    color: #F1F5F9;
    font-family: 'Inter', sans-serif;
}
section[data-testid="stMain"] > div { background: transparent; }
header[data-testid="stHeader"] { background: transparent !important; box-shadow: none; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1200px; }

/* ── Typographie ── */
h1,h2,h3 { font-family: 'Inter', sans-serif; color: #F1F5F9; }

/* ── Onglets ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    border-bottom: 1px solid #1E3050;
    background: transparent;
}
.stTabs [data-baseweb="tab"] {
    padding: 0.7rem 1.4rem;
    color: #94A3B8;
    font-weight: 600;
    font-size: 0.92rem;
    border-bottom: 2px solid transparent;
    background: transparent;
}
.stTabs [aria-selected="true"] {
    color: #FBBF24 !important;
    border-bottom: 2px solid #FBBF24 !important;
}

/* ── Boutons ── */
.stButton > button {
    background: linear-gradient(135deg, #FBBF24, #F59E0B);
    color: #1C1007;
    font-weight: 700;
    font-size: 0.95rem;
    border-radius: 12px;
    border: none;
    padding: 0.6rem 1.6rem;
    transition: opacity .2s;
}
.stButton > button:hover { opacity: .88; color: #1C1007; }

/* ── Selectbox & inputs ── */
.stSelectbox [data-baseweb="select"] > div,
.stTextInput > div > div {
    background: #1E293B !important;
    border-color: #2D4060 !important;
    color: #F1F5F9 !important;
    border-radius: 10px !important;
}

/* ── Dataframe / data_editor ── */
.stDataFrame, [data-testid="stDataEditor"] {
    border-radius: 12px;
    overflow: hidden;
}

/* ── Metric ── */
[data-testid="stMetricValue"] { color: #FBBF24; font-size: 1.6rem !important; }
[data-testid="stMetricLabel"] { color: #94A3B8; }

/* ── Caption ── */
.stCaption { color: #64748B; }

/* ── Spinner ── */
[data-testid="stSpinner"] p { color: #94A3B8; }
</style>
""",
    unsafe_allow_html=True,
)


def flag(team: str) -> str:
    """Retourne l'emoji drapeau d'une équipe."""
    return FLAGS.get(team, "🏳️")


def esc(s: str) -> str:
    """Échappe le HTML pour éviter l'injection et les bugs d'affichage."""
    return html_lib.escape(str(s))


# ─────────────────────────────────────────────
# 3. CHARGEMENT & PRÉPARATION DES DONNÉES
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def prepare_data():
    """
    Reproduit les Parties 1 et 2 du notebook :
      • Filtre sur l'ère moderne (1994 → juin 2026)
      • Calcule la forme récente de chaque équipe (10 derniers matchs)
      • Écarte les nuls, crée la cible home_win
      • Encode is_neutral / is_friendly
      • Crée les features différentielles (écarts de forme)
    """
    path = "data/results.csv"
    if not os.path.exists(path):
        os.makedirs("data", exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, path)

    df = load_results(path)
    df = df[(df["date"] >= "1994-01-01") & (df["date"] <= "2026-06-30")].copy()

    df["outcome"] = "draw"
    df.loc[df["home_score"] > df["away_score"], "outcome"] = "home_win"
    df.loc[df["home_score"] < df["away_score"], "outcome"] = "away_win"
    df["total_goals"] = df["home_score"] + df["away_score"]

    # Forme récente (via utils.py — voir commentaires dans ce fichier)
    df = add_recent_form(df, window=10, min_matches=5)
    df = df.dropna(subset=["home_avg_points", "away_avg_points"]).reset_index(drop=True)

    # Cible binaire (sans les nuls)
    data = df[df["outcome"] != "draw"].copy()
    data["home_win"] = (data["home_score"] > data["away_score"]).astype(int)

    # Encodage catégoriel
    data["is_neutral"] = (data["neutral"] == False).astype(int)  # noqa: E712
    data["is_friendly"] = (data["tournament"] == "Friendly").astype(int)

    # Features différentielles : ce qui compte, c'est l'ÉCART entre les deux équipes
    data["diff_avg_points"] = data["home_avg_points"] - data["away_avg_points"]
    data["diff_avg_goals_scored"] = (
        data["home_avg_goals_scored"] - data["away_avg_goals_scored"]
    )
    data["diff_avg_goals_conceded"] = (
        data["home_avg_goals_conceded"] - data["away_avg_goals_conceded"]
    )

    return df, data


# ─────────────────────────────────────────────
# 4. ENTRAÎNEMENT DU MODÈLE
# ─────────────────────────────────────────────
@st.cache_resource(
    show_spinner="⚙️ Entraînement du modèle RandomForestClassifier aléatoire (200 arbres)…"
)
def train_model(data: pd.DataFrame):
    """
    Découpage train/test 80-20, StandardScaler (fit sur train uniquement),
    puis RandomForestClassifier(n_estimators=200).
    Mis en cache : ne s'exécute qu'une seule fois par session.
    """
    X = data[FEATURES]
    y = data["home_win"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)  # fit + transform sur le train
    X_test_sc = scaler.transform(X_test)  # transform seul sur le test (pas de fuite)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train_sc, y_train)

    y_pred = model.predict(X_test_sc)
    accuracy = accuracy_score(y_test, y_pred)
    baseline = float(y_test.mean())
    cm = confusion_matrix(y_test, y_pred)
    importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values()

    return model, scaler, accuracy, baseline, cm, importances


# ─────────────────────────────────────────────
# 5. PRÉDICTION D'UN MATCH
# ─────────────────────────────────────────────
def predict_match(df, model, scaler, team_a: str, team_b: str):
    """
    Compare la forme actuelle des deux équipes et retourne
    (winner, proba_winner, proba_a) — identique à la Partie 4 du notebook.
    """
    form_a = get_current_form(df, team_a)
    form_b = get_current_form(df, team_b)

    row = pd.DataFrame(
        [
            {
                "diff_avg_points": form_a["avg_points"] - form_b["avg_points"],
                "diff_avg_goals_scored": form_a["avg_goals_scored"]
                - form_b["avg_goals_scored"],
                "diff_avg_goals_conceded": form_a["avg_goals_conceded"]
                - form_b["avg_goals_conceded"],
                "is_neutral": 1,
                "is_friendly": 0,
            }
        ]
    )

    proba_a = float(model.predict_proba(scaler.transform(row))[0][1])
    if proba_a >= 0.5:
        return team_a, proba_a, proba_a
    return team_b, 1 - proba_a, proba_a


# ─────────────────────────────────────────────
# 6. COMPOSANTS UI — STREAMLIT NATIF (plus de st.markdown pour les gros blocs)
# ─────────────────────────────────────────────


def render_scoreboard(team_a: str, team_b: str, winner: str, proba_a: float):
    """
    Carte "Scoreboard" construite avec des colonnes Streamlit natives
    + un seul bloc HTML pour la jauge (plus petite surface, plus sûr).
    """
    pct_a = round(proba_a * 100)
    pct_b = 100 - pct_a
    flag_a = flag(team_a)
    flag_b = flag(team_b)

    # ── Carte conteneur ──
    with st.container():
        st.markdown(
            '<div style="background:#1E293B;border:1px solid #2D4060;border-radius:20px;'
            'padding:2rem 1.5rem 1.5rem;margin-bottom:1rem;">',
            unsafe_allow_html=True,
        )

        # Ligne drapeaux + VS
        col_a, col_vs, col_b = st.columns([4, 1, 4])

        with col_a:
            st.markdown(
                f"<div style='text-align:center;font-size:3rem;line-height:1;'>{flag_a}</div>"
                f"<div style='text-align:center;font-family:Bebas Neue,sans-serif;"
                f"font-size:1.5rem;letter-spacing:.04em;margin-top:.3rem;'>{esc(team_a)}</div>",
                unsafe_allow_html=True,
            )
            if winner == team_a:
                st.markdown(
                    "<div style='text-align:center;margin-top:.5rem;'>"
                    "<span style='background:rgba(52,211,153,.15);color:#34D399;"
                    "font-size:.72rem;font-weight:700;letter-spacing:.06em;"
                    "padding:.2rem .8rem;border-radius:999px;'>✓ FAVORI</span></div>",
                    unsafe_allow_html=True,
                )

        with col_vs:
            st.markdown(
                "<div style='text-align:center;padding-top:1rem;"
                "font-family:Bebas Neue,sans-serif;font-size:1.3rem;color:#475569;'>VS</div>",
                unsafe_allow_html=True,
            )

        with col_b:
            st.markdown(
                f"<div style='text-align:center;font-size:3rem;line-height:1;'>{flag_b}</div>"
                f"<div style='text-align:center;font-family:Bebas Neue,sans-serif;"
                f"font-size:1.5rem;letter-spacing:.04em;margin-top:.3rem;'>{esc(team_b)}</div>",
                unsafe_allow_html=True,
            )
            if winner == team_b:
                st.markdown(
                    "<div style='text-align:center;margin-top:.5rem;'>"
                    "<span style='background:rgba(52,211,153,.15);color:#34D399;"
                    "font-size:.72rem;font-weight:700;letter-spacing:.06em;"
                    "padding:.2rem .8rem;border-radius:999px;'>✓ FAVORI</span></div>",
                    unsafe_allow_html=True,
                )

        st.write("")

        # Jauge de probabilité — HTML isolé, sans emoji ni conditionnel
        bar_html = (
            f"<div style='width:100%;height:16px;border-radius:999px;"
            f"background:#0F172A;overflow:hidden;border:1px solid #2D4060;display:flex;'>"
            f"<div style='width:{pct_a}%;background:linear-gradient(90deg,#FBBF24,#FDE68A);'></div>"
            f"</div>"
            f"<div style='display:flex;justify-content:space-between;margin-top:.5rem;"
            f"font-size:.85rem;color:#94A3B8;'>"
            f"<span>{esc(team_a)} — {pct_a}%</span>"
            f"<span>{pct_b}% — {esc(team_b)}</span>"
            f"</div>"
        )
        st.markdown(bar_html, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


def render_form_card(team: str, form: dict):
    """Carte 'forme récente' avec st.metric (100% natif, zéro HTML)."""
    st.markdown(
        f"<div style='background:#1E293B;border:1px solid #2D4060;border-radius:14px;"
        f"padding:1.2rem 1.4rem;height:100%;'>"
        f"<div style='font-weight:700;margin-bottom:.8rem;'>"
        f"{flag(team)} {esc(team)}</div>"
        f"<div style='color:#64748B;font-size:.78rem;margin-bottom:.8rem;'>"
        f"Moyenne sur les 10 derniers matchs</div>",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Pts / match", f"{form['avg_points']:.2f}")
    c2.metric("Buts marqués", f"{form['avg_goals_scored']:.2f}")
    c3.metric("Buts encaissés", f"{form['avg_goals_conceded']:.2f}")
    st.markdown("</div>", unsafe_allow_html=True)


def render_match_row(team_a: str, team_b: str, winner: str, probability: float):
    """Ligne compacte de résultat de match pour le tableau du tournoi."""
    col_a, col_mid, col_b = st.columns([5, 2, 5])
    is_a = winner == team_a

    with col_a:
        style = "font-weight:700;color:#F1F5F9;" if is_a else "color:#64748B;"
        st.markdown(
            f"<div style='{style}padding:.3rem 0;'>{flag(team_a)} {esc(team_a)}</div>",
            unsafe_allow_html=True,
        )
    with col_mid:
        st.markdown(
            f"<div style='text-align:center;padding:.25rem .5rem;"
            f"background:rgba(251,191,36,.12);color:#FBBF24;"
            f"border-radius:999px;font-size:.78rem;font-weight:700;'>"
            f"{probability:.0%}</div>",
            unsafe_allow_html=True,
        )
    with col_b:
        style = (
            "font-weight:700;color:#F1F5F9;text-align:right;"
            if not is_a
            else "color:#64748B;text-align:right;"
        )
        st.markdown(
            f"<div style='{style}padding:.3rem 0;'>{esc(team_b)} {flag(team_b)}</div>",
            unsafe_allow_html=True,
        )
    st.divider()


PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(14,26,46,0.6)",
    font=dict(color="#CBD5E1", family="Inter"),
    margin=dict(l=10, r=10, t=40, b=10),
)


# ─────────────────────────────────────────────
# 7. CHARGEMENT DES RESSOURCES
# ─────────────────────────────────────────────
with st.spinner("Chargement de 30 ans de football international…"):
    df, data = prepare_data()

model, scaler, accuracy, baseline, cm, importances = train_model(data)
teams = sorted(set(df["home_team"]) | set(df["away_team"]))


# ─────────────────────────────────────────────
# 8. HERO SECTION  — texte à gauche, image à droite
# ─────────────────────────────────────────────
import base64 as _b64


def _img_b64(path: str) -> str:
    """Encode l'image en base64 pour l'intégrer directement dans le HTML."""
    try:
        with open(path, "rb") as f:
            return _b64.b64encode(f.read()).decode()
    except FileNotFoundError:
        return ""


_hero_img = _img_b64("image.png")
_img_tag = (
    f"<img src='data:image/png;base64,{_hero_img}' "
    f"style='width:100%;height:100%;object-fit:cover;object-position:center top;"
    f"border-radius:18px;display:block;' alt='Coupe du Monde 2026'/>"
    if _hero_img
    else ""
)

hero_left, hero_right = st.columns([5, 4], gap="large")

with hero_left:
    st.markdown(
        "<p style='color:#FBBF24;font-size:.82rem;font-weight:700;"
        "letter-spacing:.2em;text-transform:uppercase;margin-bottom:.4rem;'>"
        "⚽ PROJET 02 · MACHINE LEARNING</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<h1 style='font-size:2.8rem;font-weight:800;line-height:1.08;"
        "margin:0 0 .7rem;'>Qui gagnera la Coupe<br>"
        "<span style='color:#FBBF24;'>du Monde 2026 ?</span></h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<p style='color:#94A3B8;font-size:1rem;line-height:1.65;margin:0 0 1.4rem;'>"
        f"Un RandomForestClassifier aléatoire de <b style='color:#CBD5E1;'>200 arbres</b> entraînée sur "
        f"<b style='color:#CBD5E1;'>{len(df):,} matchs</b> internationaux (1994 – 2026) "
        f"prédit le vainqueur de n'importe quel duel à partir de la "
        f"<b style='color:#CBD5E1;'>forme récente</b> des deux équipes.</p>",
        unsafe_allow_html=True,
    )
    # Métriques inline sous le texte
    m1, m2, m3 = st.columns(3)
    m1.metric("🎯 Précision", f"{accuracy:.0%}")
    m2.metric("📊 Baseline", f"{baseline:.0%}")
    m3.metric("🌳 Arbres", "200")

with hero_right:
    if _hero_img:
        st.markdown(
            f"<div style='border-radius:18px;overflow:hidden;box-shadow:"
            f"0 8px 40px rgba(0,0,0,.55);height:280px;'>{_img_tag}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.info(
            "Place `image.png` (l'image du projet) à la racine du dossier pour l'afficher ici."
        )

st.markdown(
    "<hr style='border-color:#1E3050;margin:1.2rem 0;'>", unsafe_allow_html=True
)


# ─────────────────────────────────────────────
# 9. ONGLETS PRINCIPAUX
# ─────────────────────────────────────────────
tab_predict, tab_tournament, tab_explore, tab_about = st.tabs(
    [
        "🔮  Prédire un match",
        "🏆  Simuler le tournoi",
        "📊  Explorer les données",
        "ℹ️  Comment ça marche",
    ]
)


# ──────────────── Onglet 1 : Prédire ────────────────
with tab_predict:
    st.write("")
    col_a, col_vs, col_b = st.columns([5, 1, 5])
    with col_a:
        team_a = st.selectbox(
            "🅰️  Équipe A",
            teams,
            index=teams.index("France") if "France" in teams else 0,
        )
    with col_vs:
        st.markdown(
            "<div style='text-align:center;padding-top:1.8rem;"
            "color:#475569;font-family:Bebas Neue,sans-serif;font-size:1.3rem;'>VS</div>",
            unsafe_allow_html=True,
        )
    with col_b:
        default_b = "Brazil" if "Brazil" in teams else teams[1]
        team_b = st.selectbox(
            "🅱️  Équipe B",
            teams,
            index=teams.index(default_b),
        )

    st.write("")

    if team_a == team_b:
        st.warning("⚠️ Choisis deux équipes différentes pour lancer une prédiction.")
    else:
        winner, probability, proba_a = predict_match(df, model, scaler, team_a, team_b)

        # Scoreboard
        render_scoreboard(team_a, team_b, winner, proba_a)

        # Cartes de forme
        fcol1, fcol2 = st.columns(2)
        with fcol1:
            render_form_card(team_a, get_current_form(df, team_a))
        with fcol2:
            render_form_card(team_b, get_current_form(df, team_b))

        st.caption(
            "Prédiction sur terrain neutre (`is_neutral=1`), match compétitif "
            "(`is_friendly=0`) — comme en phase finale de Coupe du Monde."
        )


# ──────────────── Onglet 2 : Tournoi ────────────────
with tab_tournament:
    st.write("")
    st.markdown(
        "Modifie le tableau des 32 qualifiés si tu veux, "
        "puis clique sur **Lancer la simulation**."
    )

    bracket_df = pd.DataFrame(DEFAULT_ROUND_OF_32, columns=["Équipe A", "Équipe B"])
    edited = st.data_editor(
        bracket_df,
        column_config={
            "Équipe A": st.column_config.SelectboxColumn(
                "Équipe A", options=teams, required=True
            ),
            "Équipe B": st.column_config.SelectboxColumn(
                "Équipe B", options=teams, required=True
            ),
        },
        hide_index=True,
        width="stretch",
    )

    if st.button("🏁 Lancer la simulation du tournoi"):
        current_round = list(edited.itertuples(index=False, name=None))
        champion = None

        for round_name in ROUND_NAMES:
            st.markdown(
                f"<p style='font-family:Bebas Neue,sans-serif;color:#FBBF24;"
                f"font-size:1.15rem;letter-spacing:.08em;margin:1.4rem 0 .6rem;'>"
                f"▸ {esc(round_name.upper())}</p>",
                unsafe_allow_html=True,
            )
            winners = []
            for a, b in current_round:
                w, p, _ = predict_match(df, model, scaler, a, b)
                winners.append(w)
                render_match_row(a, b, w, p)
            current_round = list(zip(winners[::2], winners[1::2]))
            champion = winners[0] if len(winners) == 1 else None

        if champion:
            st.balloons()
            st.markdown(
                f"<div style='text-align:center;background:linear-gradient(135deg,"
                f"rgba(251,191,36,.18),rgba(251,191,36,.04));"
                f"border:1px solid #FBBF24;border-radius:20px;padding:2.5rem;"
                f"margin-top:1.2rem;'>"
                f"<div style='font-size:4rem;'>{flag(champion)}</div>"
                f"<div style='font-family:Bebas Neue,sans-serif;font-size:2.4rem;"
                f"color:#FBBF24;margin-top:.4rem;'>🏆 {esc(champion.upper())} — CHAMPION 2026</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


# ──────────────── Onglet 3 : Explorer ────────────────
with tab_explore:
    st.write("")

    r1c1, r1c2 = st.columns(2)

    with r1c1:
        st.markdown("**⚖️ Avantage du terrain — mythe ou réalité ?**")
        home_adv = (
            df[df["neutral"] == False]["outcome"]  # noqa: E712
            .value_counts(normalize=True)
            .rename(
                {
                    "home_win": "Victoire domicile",
                    "draw": "Nul",
                    "away_win": "Victoire extérieur",
                }
            )
        )
        fig1 = px.bar(
            home_adv,
            orientation="h",
            color=home_adv.index,
            color_discrete_map={
                "Victoire domicile": "#34D399",
                "Nul": "#64748B",
                "Victoire extérieur": "#F87171",
            },
        )
        fig1.update_layout(
            **PLOTLY_LAYOUT,
            showlegend=False,
            height=240,
            xaxis_title="Proportion",
            yaxis_title="",
        )
        st.plotly_chart(fig1, width="stretch")

    with r1c2:
        st.markdown("**🏅 Top 10 des équipes (victoires depuis 1994)**")
        wins_home = df[df["outcome"] == "home_win"]["home_team"].value_counts()
        wins_away = df[df["outcome"] == "away_win"]["away_team"].value_counts()
        top10 = (
            wins_home.add(wins_away, fill_value=0).sort_values(ascending=False).head(10)
        )
        fig2 = px.bar(top10.sort_values(), orientation="h")
        fig2.update_traces(marker_color="#FBBF24")
        fig2.update_layout(
            **PLOTLY_LAYOUT, height=240, xaxis_title="Victoires", yaxis_title=""
        )
        st.plotly_chart(fig2, width="stretch")

    r2c1, r2c2 = st.columns(2)

    with r2c1:
        st.markdown("**⚽ Évolution du nombre de buts par match**")
        gpy = df.groupby("year")["total_goals"].mean()
        fig3 = px.line(gpy, markers=True)
        fig3.update_traces(line_color="#FBBF24", marker_color="#FBBF24")
        fig3.update_layout(
            **PLOTLY_LAYOUT,
            height=240,
            showlegend=False,
            xaxis_title="Année",
            yaxis_title="Buts / match",
        )
        st.plotly_chart(fig3, width="stretch")

    with r2c2:
        st.markdown("**🧠 Importance des features dans les décisions du modèle**")
        fig4 = px.bar(importances, orientation="h")
        fig4.update_traces(marker_color="#34D399")
        fig4.update_layout(
            **PLOTLY_LAYOUT,
            height=240,
            showlegend=False,
            xaxis_title="Importance",
            yaxis_title="",
        )
        st.plotly_chart(fig4, width="stretch")

    st.markdown("**🎯 Matrice de confusion (jeu de test — 20% des matchs)**")
    labels = ["Pas de victoire\ndomicile", "Victoire\ndomicile"]
    fig5 = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale=[[0, "#0F172A"], [1, "#FBBF24"]],
            showscale=False,
            text=cm,
            texttemplate="%{text}",
            textfont=dict(size=18, color="#0F172A"),
        )
    )
    fig5.update_layout(
        **PLOTLY_LAYOUT, height=300, xaxis_title="Prédit", yaxis_title="Réel"
    )
    st.plotly_chart(fig5, width="stretch")


# ──────────────── Onglet 4 : Comment ça marche ────────────────
with tab_about:
    st.write("")

    steps = [
        (
            "1️⃣ Les données",
            f"**{len(df):,} matchs internationaux** (1994 → juin 2026), issus du jeu de données public "
            "[martj42/international_results](https://github.com/martj42/international_results) (licence CC0). "
            "Le fichier est téléchargé automatiquement au premier lancement si absent.",
        ),
        (
            "2️⃣ Les features",
            "Pour chaque match, on calcule la **forme récente** des deux équipes "
            "(points, buts marqués, buts encaissés en moyenne sur leurs 10 derniers matchs), "
            "puis on ne retient que l'**écart** entre les deux : ce qui compte, c'est "
            "*qui est le plus en forme*, pas la forme absolue.",
        ),
        (
            "3️⃣ Le modèle",
            "Une **forêt aléatoire** (`RandomForestClassifier`, scikit-learn) : "
            "200 arbres de décision, chacun entraîné sur un échantillon légèrement différent des données, "
            "qui **votent ensemble** pour la prédiction finale. Robuste, pas besoin de normaliser.",
        ),
        (
            "4️⃣ L'évaluation",
            f"Testé sur **20% des matchs** que le modèle n'a jamais vus. Résultat : "
            f"**{accuracy:.1%} de bonnes prédictions**, contre **{baseline:.1%}** pour un modèle "
            f'"idiot" qui prédirait toujours la victoire à domicile. '
            f"Pour comparaison, les bookmakers pros plafonnent souvent autour de **70%** "
            f"sur ce type de prédiction — le football reste imprévisible par nature !",
        ),
    ]

    for title, body in steps:
        with st.expander(title, expanded=True):
            st.markdown(body)

    st.info(
        "💡 **Astuce** : Le chargement des données et l'entraînement sont mis en cache "
        "(`@st.cache_data` / `@st.cache_resource`). Ils ne s'exécutent qu'une seule fois, "
        "même si tu navigues entre les onglets ou changes les équipes.",
        icon="🔧",
    )
