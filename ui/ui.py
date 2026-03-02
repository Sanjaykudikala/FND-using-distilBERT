import streamlit as st
import sys
import os
from typing import Dict, List
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# Add project root (parent of ui/) to sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.inference import predict


class StreamlitFakeNewsApp:

    def run(self):
        st.set_page_config(
            page_title="Fake News Detector (DistilBERT)",
            page_icon="📰",
            layout="wide"
        )

        st.title("📰 Fake News Detector")
        st.markdown("DistilBERT-based Fake News Classification")
        st.markdown("---")

        st.sidebar.title("📌 Navigation")
        mode = st.sidebar.radio(
            "Choose Mode",
            ["Single Article", "Batch Analysis"]
        )

        if mode == "Single Article":
            self.single_article_mode()
        else:
            self.batch_mode()

    # ---------- SINGLE ARTICLE ----------
    def single_article_mode(self):
        st.header("📝 Single Article Analysis")

        text = st.text_area(
            "Enter news text",
            height=250,
            placeholder="Paste the news article here..."
        )

        if st.button("🔍 Analyze", type="primary"):
            if not text.strip():
                st.warning("Please enter some text")
                return

            with st.spinner("Analyzing with DistilBERT..."):
                label = predict(text)

            is_fake = label == "Fake News"

            col1, col2 = st.columns(2)

            with col1:
                if is_fake:
                    st.error("⚠️ FAKE NEWS")
                else:
                    st.success("✅ REAL NEWS")

            with col2:
                st.metric("Prediction", label)

            self.show_chart(is_fake)

    # ---------- BATCH ----------
    def batch_mode(self):
        st.header("📚 Batch Analysis")

        batch_text = st.text_area(
            "Enter multiple articles (one per line)",
            height=300,
            placeholder="Article 1\nArticle 2\nArticle 3"
        )

        if st.button("🔍 Analyze Batch", type="primary"):
            articles = [a.strip() for a in batch_text.split("\n") if a.strip()]

            if not articles:
                st.warning("No articles found")
                return

            with st.spinner("Analyzing batch..."):
                results = [predict(a) for a in articles]

            df = pd.DataFrame({
                "Article": articles,
                "Prediction": results
            })

            fake_count = results.count("Fake News")
            real_count = results.count("Real News")

            col1, col2, col3 = st.columns(3)
            col1.metric("Total", len(results))
            col2.metric("Fake", fake_count)
            col3.metric("Real", real_count)

            fig = px.pie(
                values=[real_count, fake_count],
                names=["Real News", "Fake News"],
                title="Prediction Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(df, use_container_width=True)

    # ---------- CHART ----------
    def show_chart(self, is_fake: bool):
        fig = go.Figure(
            data=[
                go.Bar(
                    x=["Real News", "Fake News"],
                    y=[0, 1] if is_fake else [1, 0]
                )
            ]
        )
        fig.update_layout(height=250, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)


# ---------- MAIN ----------
if __name__ == "__main__":
    app = StreamlitFakeNewsApp()
    app.run()
