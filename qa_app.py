"""
Assignement 2 - Policy QnA bot
using flask and tfidf to find answers from policy docs
run with: python qa_app.py
"""

import os
import numpy as np
from flask import Flask,request,jsonify,send_from_directory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


myapp = Flask(__name__,static_folder=".",static_url_path="")

basepath = os.path.dirname(os.path.abspath(__file__))

# the 3 policy files we are using
doc_files = {
    "Leave Policy" : "leave_policy.txt",
    "IT Policy":"it_policy.txt",
    "Travel Policy" :  "travel_policy.txt",
}

thresh =  0.08
notfound_msg= "Information not available in policy documents."


def get_sentences(txt):
    all_lines = txt.strip().split("\n")
    result = []
    for ln in all_lines:
        ln = ln.strip()
        if not ln or (not ln[0].isdigit() and "Policy" in ln):
            continue
        # remove numbering like "1. " etc
        if len(ln) > 2 and ln[1] == ".":
            ln = ln[3:].strip()
        result.append(ln)
    return result


all_text = []
doc_labels  = []

for dname,fname in doc_files.items():
    fpath =  os.path.join(basepath , fname)
    with open(fpath,"r",encoding="utf-8") as fhandle:
        raw = fhandle.read()
    for s in get_sentences(raw):
        all_text.append(s)
        doc_labels.append(dname)

# build tfidf index
v = TfidfVectorizer(stop_words="english",ngram_range=(1,2))
tfidf_mat =  v.fit_transform(all_text)

print(f"Loaded {len(all_text)} sentances from {len(doc_files)} files")



@myapp.route("/")
def home():
    return send_from_directory(basepath,"qa_index.html")


@myapp.route("/api/ask",methods=["POST"])
def handle_query():
    incoming = request.get_json()
    usr_q = (incoming or {}).get("query","").strip()

    if not usr_q:
        return jsonify({"error":"no query given"}),400

    q_vec = v.transform([usr_q])
    sim_scores = cosine_similarity(q_vec , tfidf_mat).flatten()

    top_i = int(np.argmax(sim_scores))
    top_score = float(sim_scores[top_i])

    if top_score < thresh:
        return jsonify({
          "answer" : notfound_msg,
          "source" :  None,
          "score":top_score,
           "found" : False
        })

    return jsonify({
        "answer":  all_text[top_i],
        "source": doc_labels[top_i],
        "score" :round(float(top_score),3),
        "found":True
    })


@myapp.route("/api/corpus")
def show_corpus():
    return jsonify([{"text":t,"source":s} for t,s in zip(all_text,doc_labels)])


if __name__=="__main__":
    myapp.run(debug=True,port=5000)
