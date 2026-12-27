import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


MODEL_REPO = "zhouxingcoding/distilbert-text-classifier"

@st.cache_resource(show_spinner="正在加载模型…")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_REPO)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()
LABELS = model.config.id2label

st.set_page_config(page_title="DistilBERT 文本二分类", layout="centered")
st.title("DistilBERT 文本二分类")
st.caption("基于 distilbert-base-uncased 微调的二分类模型")

text = st.text_area("输入文本", height=150, placeholder="在这里粘贴一段要分类的文本…")

if st.button("开始预测") and text.strip():
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0].tolist()
    for i in range(len(probs)):
        st.write(f"**{LABELS[i]}**：{probs[i]:.4f}")