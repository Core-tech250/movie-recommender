import streamlit as st
import pickle

st.set_page_config(page_title='CineMatch', page_icon='🎬', layout='wide')

@st.cache_data
def load_model():
    movies = pickle.load(open('movies.pkl', 'rb'))
    similarity = pickle.load(open('similarity.pkl', 'rb'))
    return movies, similarity

movies, similarity = load_model()

# ── HEADER ──
st.title('🎬 CineMatch — Movie Recommendation System')
st.markdown('*Content-based filtering · Cosine Similarity · **4,806 TMDB movies***')
st.divider()

# ── SEARCH ──
selected = st.selectbox('🔍 Search a movie:', sorted(movies['title'].values))

if st.button('🚀 Get Recommendations', use_container_width=True):
    idx = movies[movies['title'] == selected].index[0]
    distances = sorted(
        list(enumerate(similarity[idx])),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    st.divider()
    st.subheader(f'Top 5 movies similar to **{selected}**')
    st.caption('Ranked by cosine similarity score')

    cols = st.columns(5)
    for col, (i, score) in zip(cols, distances):
        with col:
            st.markdown('### 🎥')
            st.markdown(f'**{movies.iloc[i].title}**')
            st.progress(float(score))
            st.caption(f'Match: {round(score * 100)}%')

    st.divider()

# ── FOOTER ──
st.markdown('**How it works:** Data Loading → JSON Parsing → Tag Building → Porter Stemmer → CountVectorizer(5000) → Cosine Similarity')