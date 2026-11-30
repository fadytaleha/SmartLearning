"""
Interface moderne SmartLearning (Streamlit + Custom CSS).
Lancer : streamlit run app.py
"""
import json
import pandas as pd
import streamlit as st
from core.engine import SmartLearningEngine
from core.sentiment import save_feedback, load_feedbacks

st.set_page_config(page_title="SmartLearning · Votre Parcours IA", page_icon="🎓", layout="wide")

st.markdown("""
<style>
    @keyframes fadeSlideUp {
        0% {
            opacity: 0;
            transform: translateY(14px);
        }
        100% {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes subtlePulse {
        0%, 100% {
            box-shadow: 0 0 0 0 rgba(99, 102, 241, 0.25);
        }
        50% {
            box-shadow: 0 0 18px 2px rgba(99, 102, 241, 0.35);
        }
    }

    .block-container {
        padding-top: 4rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }

    /* En-tête produit */
    .hero-header {
        background: linear-gradient(135deg, #1E1B4B 0%, #0F172A 55%, #1E293B 100%);
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-radius: 18px;
        padding: 28px 32px;
        margin-bottom: 24px;
        animation: fadeSlideUp 0.5s ease-out forwards;
    }
    .hero-tag {
        display: inline-block;
        background: rgba(99, 102, 241, 0.2);
        color: #A5B4FC;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        padding: 4px 12px;
        border-radius: 999px;
        margin-bottom: 10px;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0 0 8px 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #CBD5E1;
        margin: 0;
        line-height: 1.5;
    }

    /* Cartes KPI */
    div[data-testid="stMetric"] {
        background-color: #1E293B;
        border: 1px solid #334155;
        padding: 18px 22px;
        border-radius: 14px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
        transition: transform 0.25s ease, border-color 0.25s ease;
        animation: fadeSlideUp 0.6s ease-out forwards;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        border-color: #6366F1;
    }

    /* Badges compétences */
    .badge-missing, .badge-prereq, .badge-known {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.86rem;
        font-weight: 500;
        margin: 4px 6px 4px 0;
        transition: transform 0.2s ease, filter 0.2s ease;
        animation: fadeSlideUp 0.5s ease-out forwards;
    }
    .badge-missing:hover, .badge-prereq:hover, .badge-known:hover {
        transform: scale(1.04);
        filter: brightness(1.12);
    }
    .badge-missing {
        background-color: rgba(244, 63, 94, 0.14);
        color: #FDA4AF;
        border: 1px solid rgba(244, 63, 94, 0.4);
    }
    .badge-prereq {
        background-color: rgba(245, 158, 11, 0.14);
        color: #FCD34D;
        border: 1px solid rgba(245, 158, 11, 0.4);
    }
    .badge-known {
        background-color: rgba(16, 185, 129, 0.14);
        color: #6EE7B7;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }

    /* Cartes de cours */
    .course-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-left: 5px solid #6366F1;
        border-radius: 14px;
        padding: 22px 24px;
        margin-bottom: 16px;
        transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.25s ease, border-color 0.25s ease;
        animation: fadeSlideUp 0.65s ease-out forwards;
    }
    .course-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 24px -8px rgba(0, 0, 0, 0.4);
        border-color: #6366F1;
    }
    .course-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 16px;
        margin-bottom: 10px;
    }
    .course-step {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #A5B4FC;
        margin-bottom: 4px;
    }
    .course-title {
        font-size: 1.18rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
    }
    .course-meta {
        font-size: 0.88rem;
        color: #94A3B8;
        margin-bottom: 14px;
    }
    .skill-pill {
        display: inline-block;
        background-color: #0F172A;
        color: #CBD5E1;
        border: 1px solid #334155;
        padding: 3px 11px;
        border-radius: 6px;
        font-size: 0.8rem;
        margin-right: 6px;
        margin-top: 4px;
    }
    .btn-coursera {
        display: inline-block;
        background: linear-gradient(135deg, #6366F1, #4F46E5);
        color: #FFFFFF !important;
        text-decoration: none;
        font-weight: 600;
        font-size: 0.88rem;
        padding: 10px 18px;
        border-radius: 10px;
        white-space: nowrap;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        animation: subtlePulse 3s infinite;
    }
    .btn-coursera:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(99, 102, 241, 0.45);
    }

    /* Boîte diagnostic */
    .diag-box {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 20px;
        height: 100%;
        animation: fadeSlideUp 0.55s ease-out forwards;
    }
</style>
""", unsafe_allow_html=True)

LEVELS_FR = {"Débutant": "Beginner", "Intermédiaire": "Intermediate", "Avancé": "Advanced"}
LEVEL_LABELS_FR = {
    "Beginner": "Débutant",
    "Intermediate": "Intermédiaire",
    "Advanced": "Avancé",
    "Non précisé": "Tous niveaux",
}
LEVEL_BADGE_COLOR = {
    "Beginner": "#10B981",
    "Intermediate": "#38BDF8",
    "Advanced": "#C084FC",
    "Non précisé": "#94A3B8",
}


def format_coursera_url(raw_url: str) -> str:
    if not isinstance(raw_url, str) or not raw_url.strip():
        return "https://www.coursera.org"
    u = raw_url.strip()
    if u.startswith("http://") or u.startswith("https://"):
        return u
    if not u.startswith("/"):
        u = "/" + u
    return f"https://www.coursera.org{u}"

def generate_interactive_html(job_name: str, hours: int, result: dict, skill_label: dict) -> str:
    courses_html = ""
    for p in result["path"]:
        url = format_coursera_url(p["url"])
        skills_str = ", ".join(skill_label[s] for s in p["coverage_scores"])
        courses_html += f"""
        <div class="card course-item">
            <label class="check-wrap">
                <input type="checkbox" class="progress-check" onchange="updateProgress()">
                <span>Étape {p['order']} · {p['title']}</span>
            </label>
            <div class="meta">⏱️ {p['hours']:.0f}h · Niveau : {p['level']} · Compétences : {skills_str}</div>
            <a href="{url}" target="_blank" class="btn">Ouvrir sur Coursera ↗</a>
        </div>"""

    weeks_html = ""
    for w in result["plan"]:
        items_str = "<br>".join(f"• {i['title']} <b>({i['hours']:g}h)</b>" for i in w["items"])
        milestone = f"<div class='mile'>🏁 {' · '.join(w['milestones'])}</div>" if w["milestones"] else ""
        weeks_html += f"""
        <div class="week-card">
            <div class="week-title">Semaine {w['week']}</div>
            <div>{items_str}</div>
            {milestone}
        </div>"""

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Mon Parcours · {job_name}</title>
<style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0F172A; color: #F8FAFC; margin: 0; padding: 32px 20px; }}
    .container {{ max-width: 900px; margin: auto; }}
    .header {{ background: linear-gradient(135deg, #1E1B4B, #1E293B); border: 1px solid #312E81; padding: 28px; border-radius: 16px; margin-bottom: 24px; }}
    .header h1 {{ margin: 0 0 8px 0; font-size: 1.8rem; }}
    .header p {{ margin: 0; color: #A5B4FC; }}
    .progress-box {{ background: #1E293B; border: 1px solid #334155; padding: 18px 22px; border-radius: 14px; margin-bottom: 24px; }}
    .bar-bg {{ background: #0F172A; height: 12px; border-radius: 999px; overflow: hidden; margin-top: 10px; }}
    .bar-fill {{ background: linear-gradient(90deg, #10B981, #34D399); height: 100%; width: 0%; transition: width 0.3s ease; }}
    .card {{ background: #1E293B; border: 1px solid #334155; border-left: 4px solid #6366F1; padding: 18px 20px; border-radius: 12px; margin-bottom: 14px; }}
    .check-wrap {{ display: flex; align-items: center; gap: 10px; font-size: 1.1rem; font-weight: 700; cursor: pointer; }}
    .check-wrap input {{ width: 18px; height: 18px; accent-color: #10B981; cursor: pointer; }}
    .done {{ opacity: 0.55; border-left-color: #10B981; }}
    .meta {{ color: #94A3B8; font-size: 0.9rem; margin: 8px 0 12px 28px; }}
    .btn {{ display: inline-block; margin-left: 28px; background: #6366F1; color: #fff; text-decoration: none; padding: 7px 14px; border-radius: 8px; font-size: 0.85rem; font-weight: 600; }}
    .week-card {{ background: #1E293B; border: 1px solid #334155; padding: 14px 18px; border-radius: 10px; margin-bottom: 10px; }}
    .week-title {{ color: #A5B4FC; font-weight: 700; margin-bottom: 6px; }}
    .mile {{ color: #34D399; font-size: 0.85rem; font-weight: 600; margin-top: 6px; }}
    .print-btn {{ background: #334155; color: #fff; border: none; padding: 10px 18px; border-radius: 10px; cursor: pointer; font-weight: 600; float: right; }}
    @media print {{ body {{ background: #fff; color: #000; }} .card, .week-card, .header, .progress-box {{ background: #f8fafc; border-color: #cbd5e1; color: #000; }} .btn, .print-btn {{ display: none; }} }}
</style>
</head>
<body>
<div class="container">
    <div class="header">
        <button class="print-btn" onclick="window.print()">🖨️ Imprimer / PDF</button>
        <h1>🎓 Feuille de route · {job_name}</h1>
        <p>{len(result['path'])} formations · {result['total_hours']:.0f} heures au total · {result['total_weeks']} semaines ({hours}h/semaine)</p>
    </div>
    <div class="progress-box">
        <div style="display:flex; justify-content:space-between; font-weight:700;">
            <span>Votre progression</span>
            <span id="pct-text">0% terminé</span>
        </div>
        <div class="bar-bg"><div class="bar-fill" id="bar"></div></div>
    </div>
    <h2>1. Vos formations (cochez au fur et à mesure)</h2>
    {courses_html}
    <h2 style="margin-top:32px;">2. Planning semaine par semaine</h2>
    {weeks_html}
</div>
<script>
    function updateProgress() {{
        const boxes = document.querySelectorAll('.progress-check');
        let checked = 0;
        boxes.forEach((b, idx) => {{
            b.closest('.card').classList.toggle('done', b.checked);
            if (b.checked) checked++;
            localStorage.setItem('sl_step_' + idx, b.checked);
        }});
        const pct = boxes.length ? Math.round((checked / boxes.length) * 100) : 0;
        document.getElementById('bar').style.width = pct + '%';
        document.getElementById('pct-text').innerText = pct + '% terminé';
    }}
    window.onload = () => {{
        document.querySelectorAll('.progress-check').forEach((b, idx) => {{
            if (localStorage.getItem('sl_step_' + idx) === 'true') b.checked = true;
        }});
        updateProgress();
    }};
</script>
</body>
</html>"""

@st.cache_resource(show_spinner="Préparation de votre conseiller pédagogique intelligent...")
def load_engine():
    return SmartLearningEngine()


engine = load_engine()
skill_label = {s: v["label_fr"] for s, v in engine.skills.items()}
label_to_skill = {v: k for k, v in skill_label.items()}

with st.sidebar:
    st.markdown("## 🎯 Votre Profil")
    st.caption("Personnalisez vos objectifs pour générer une feuille de route sur mesure.")
    job_id = st.selectbox(
        "Métier visé", list(engine.jobs), format_func=lambda j: engine.jobs[j]["label_fr"]
    )
    level_fr = st.radio("Votre niveau actuel", list(LEVELS_FR), horizontal=True)
    hours = st.slider("Disponibilité (heures / semaine)", 1, 35, 8)
    known_labels = st.multiselect(
        "Compétences déjà acquises",
        sorted(label_to_skill),
        placeholder="Sélectionnez vos acquis...",
    )
    prefer_practice = st.toggle("Privilégier les projets pratiques", value=True)
    interests = st.text_input("Centres d'intérêt", placeholder="ex : finance, santé, sport...")

profile = {
    "target_job": job_id,
    "known_skills": [label_to_skill[l] for l in known_labels],
    "level": LEVELS_FR[level_fr],
    "hours_per_week": hours,
    "prefer_practice": prefer_practice,
    "interests": interests,
}
result = engine.recommend(profile)
job_name = engine.jobs[job_id]["label_fr"]

st.markdown(f"""
<div class="hero-header">
    <span class="hero-tag">Orientation & Apprentissage Adaptatif</span>
    <h1 class="hero-title">🎓 Votre parcours vers le métier de {job_name}</h1>
    <p class="hero-subtitle">
        Un programme d'apprentissage progressif conçu sur mesure selon vos acquis, vos objectifs de carrière
        et votre rythme de <b>{hours} heures par semaine</b>.
    </p>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Compétences à acquérir", len(result["gap"]["missing"]))
c2.metric("Formations sélectionnées", len(result["path"]))
c3.metric("Volume d'étude total", f"{result['total_hours']:.0f} h")
c4.metric("Durée estimée", f"{result['total_weeks']} semaines")

st.markdown("<br>", unsafe_allow_html=True)

tab_parcours, tab_planning, tab_analyse, tab_feedback = st.tabs([
    "🧭 Feuille de route & Compétences",
    "📅 Calendrier d'apprentissage",
    "✨ Méthodologie de recommandation",
    "💬 Retours & Évolution IA"
])

with tab_parcours:
    st.markdown("### 1. Bilan de vos compétences")
    st.caption("Identification automatique des compétences clés requises pour votre objectif professionnel.")

    gap = result["gap"]
    col_miss, col_ok = st.columns(2, gap="medium")

    with col_miss:
        st.markdown("**Compétences à développer**")
        if gap["missing"]:
            badges_html = ""
            for s in gap["missing"]:
                if s in gap["added_prerequisites"]:
                    badges_html += f'<span class="badge-prereq">⚡ {skill_label[s]} · Prérequis essentiel</span>'
                else:
                    badges_html += f'<span class="badge-missing">🎯 {skill_label[s]}</span>'
            st.markdown(badges_html, unsafe_allow_html=True)
        else:
            st.success("Félicitations ! Vous possédez déjà toutes les compétences requises.")

    with col_ok:
        st.markdown("**Compétences déjà maîtrisées**")
        if gap["already_known"]:
            known_html = "".join(f'<span class="badge-known">✓ {skill_label[s]}</span>' for s in gap["already_known"])
            st.markdown(known_html, unsafe_allow_html=True)
        else:
            st.info("Aucune compétence préalable sélectionnée pour ce métier.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 2. Votre programme de formation étape par étape")
    st.caption("Les formations sont classées dans l'ordre pédagogique idéal pour faciliter votre montée en compétence.")

    if result["path"]:
        for p in result["path"]:
            course_url = format_coursera_url(p["url"])
            lvl_color = LEVEL_BADGE_COLOR.get(p["level"], "#6366F1")
            lvl_text = LEVEL_LABELS_FR.get(p["level"], p["level"])
            rating_txt = f"⭐ {p['rating']}/5 ({p['n_reviews']:,} avis)" if p["rating"] else "Nouvelle formation"
            match_pct = min(99, int(p["score"] * 45)) if p["score"] < 2.2 else 99
            skills_pills = "".join(
                f'<span class="skill-pill">✓ {skill_label[s]}</span>'
                for s in p["coverage_scores"]
            )

            st.markdown(f"""
            <div class="course-card" style="border-left-color: {lvl_color};">
                <div class="course-header">
                    <div>
                        <div class="course-step">Étape {p['order']} sur {len(result['path'])}</div>
                        <p class="course-title">{p['title']}</p>
                        <div class="course-meta">
                            <span style="color:{lvl_color}; font-weight:600;">● Niveau {lvl_text}</span>
                            &nbsp;·&nbsp; ⏱️ {p['hours']:.0f} heures estimées
                            &nbsp;·&nbsp; {rating_txt}
                            &nbsp;·&nbsp; Pertinence : <b>{match_pct}%</b>
                        </div>
                    </div>
                    <a href="{course_url}" target="_blank" rel="noopener noreferrer" class="btn-coursera">
                        Accéder à la formation ↗
                    </a>
                </div>
                <div>{skills_pills}</div>
            </div>
            """, unsafe_allow_html=True)

            if p["prerequisite_warning"]:
                st.warning(
                    "Notion recommandée avant de démarrer ce module : "
                    + ", ".join(skill_label[s] for s in p["prerequisite_warning"])
                )
    else:
        st.success("Votre profil répond déjà à l'ensemble des exigences de ce métier !")

    if result["uncovered_skills"]:
        st.info(
            "Certaines compétences avancées seront accessibles dès que vous aurez validé les étapes intermédiaires : "
            + ", ".join(skill_label[s] for s in result["uncovered_skills"])
        )

with tab_planning:
    st.markdown(f"### Votre calendrier sur {result['total_weeks']} semaines")
    st.caption(f"Répartition équilibrée de votre charge de travail à raison de {hours} heures par semaine.")

    if result["plan"]:
        rows, chart_rows = [], []
        for w in result["plan"]:
            rows.append({
                "Semaine": f"Semaine {w['week']}",
                "Programme de la semaine": " + ".join(f"{i['title']} ({i['hours']:g}h)" for i in w["items"]),
                "Objectif validé": " · ".join(w["milestones"]) if w["milestones"] else "Progression en cours",
            })
            for i in w["items"]:
                chart_rows.append({"Semaine": w["week"], "Formation": i["title"], "Heures": i["hours"]})

        chart = pd.DataFrame(chart_rows).pivot_table(
            index="Semaine", columns="Formation", values="Heures", aggfunc="sum", fill_value=0
        )
        st.bar_chart(chart, height=320)
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

        html_file = generate_interactive_html(job_name, hours, result, skill_label)
        st.download_button(
            "📥 Télécharger mon programme interactif",
            html_file,
            file_name=f"programme_{job_id}.html",
            mime="text/html",
        )

with tab_analyse:
    st.markdown("### Comment votre parcours est-il construit ?")
    st.write(
        "Notre système d'intelligence artificielle analyse des milliers de formations pour sélectionner "
        "la combinaison la plus efficace et la plus cohérente selon votre profil :"
    )

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        st.info("**1. Analyse des besoins**\n\nIdentification des compétences clés du métier visé et détection automatique des prérequis indispensables.")
    with col_m2:
        st.info("**2. Sélection intelligente**\n\nChoix des formations les mieux notées qui couvrent un maximum de vos objectifs en un minimum de temps.")
    with col_m3:
        st.info("**3. Progression logique**\n\nOrdonnancement des cours des bases fondamentales vers les notions avancées, adapté à votre emploi du temps.")

    st.markdown("#### Détail des critères par formation recommandée")
    for p in result["path"]:
        f = p["factors"]
        st.markdown(
            f"**{p['order']}. {p['title']}**  \n"
            f"Qualité pédagogique : `{int(f['quality']*100)}%` · "
            f"Adéquation niveau : `{int(f['level']*100)}%` · "
            f"Profondeur du cours : `{int(f['depth']*100)}%`"
        )
        
        
with tab_feedback:
    st.markdown("### 💬 Votre avis fait évoluer SmartLearning")
    st.caption(
        "Après avoir suivi une formation, partagez votre ressenti en une phrase. "
        "Notre modèle d'analyse des sentiments évalue votre satisfaction et ajuste automatiquement les futures recommandations."
    )

    if result["path"]:
        with st.form("feedback_form", clear_on_submit=True):
            course_choices = {f"Étape {p['order']} · {p['title']}": p for p in result["path"]}
            selected_label = st.selectbox("Formation suivie", list(course_choices.keys()))
            user_comment = st.text_input(
                "Votre ressenti après ce cours",
                placeholder="Ex : Cours très clair et concret, les exercices pratiques m'ont beaucoup aidé !"
            )
            submitted = st.form_submit_button("Envoyer mon avis à l'IA")

            if submitted and user_comment.strip():
                chosen_course = course_choices[selected_label]
                saved = save_feedback(chosen_course["course_id"], chosen_course["title"], user_comment)
                st.success(
                    f"Merci ! Ressenti détecté : **{saved['sentiment_label']}** "
                    f"(score sémantique : `{saved['sentiment_score']:+g}`). "
                    "Ce retour est désormais pris en compte par le moteur de recommandation."
                )
                st.rerun()

    history = load_feedbacks()
    if history:
        st.markdown("#### Historique des retours étudiants analysés")
        for fb in reversed(history[-6:]):
            badge_col = "#10B981" if fb["sentiment_score"] > 0 else ("#F43F5E" if fb["sentiment_score"] < 0 else "#94A3B8")
            st.markdown(f"""
            <div style="background:#1E293B; border:1px solid #334155; border-left:4px solid {badge_col}; padding:14px 18px; border-radius:10px; margin-bottom:10px;">
                <div style="display:flex; justify-content:space-between; font-size:0.85rem; color:#94A3B8; margin-bottom:4px;">
                    <span><b>{fb['course_title']}</b> · {fb['timestamp']}</span>
                    <span style="color:{badge_col}; font-weight:700;">{fb['sentiment_label']} ({fb['sentiment_score']:+g})</span>
                </div>
                <div style="color:#F8FAFC; font-size:0.95rem;">« {fb['comment']} »</div>
            </div>
            """, unsafe_allow_html=True)