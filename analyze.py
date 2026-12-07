"""
사기 통화 판별 분석
데이터: KorCCVi v2 통화 단위 CSV (사기 = 금융감독원 보이스피싱지킴이 공개 녹취, 정상 = AI Hub 전화망 음성 데이터)
사용법: python3 analyze.py <KorCCVi_v2_multimodal_calls.csv> <출력 폴더>
"""
import sys, re, json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix

src, out = sys.argv[1], sys.argv[2]
raw = pd.read_csv(src)

# ---------- ③ 구조 파악 ----------
structure = {
    "rows_all": int(len(raw)),
    "columns": raw.columns.tolist(),
    "class_all": raw["class"].value_counts().to_dict(),
}

# ---------- ⑥ 전처리 ----------
# 1) 중복 녹음, 기존 시험용으로 따로 둔 통화를 뺀 1,188통만 사용 (데이터 제공자가 정한 정제 기준)
d = raw[raw["in_filtered_1188"] == 1].copy()
# 2) 빈 문장 제거
d = d[d["transcript"].fillna("").str.strip().str.len() > 0]
# 3) 숫자는 계좌·전화번호 같은 개인정보일 수 있어 하나의 기호로 바꿈
# 4) 한글 외 기호 정리
def clean(t):
    t = re.sub(r"\d+", " 숫자 ", t)
    t = re.sub(r"[^가-힣\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()
d["clean"] = d["transcript"].map(clean)
# 5) 단어로 나누기: 띄어쓰기 단위로 자르고 끝에 붙은 조사를 떼어 냄
JOSA = sorted(["은","는","이","가","을","를","에","의","도","로","으로","에서","께서","와","과","한테","만","에게","까지","부터","랑","이랑","하고"], key=len, reverse=True)  # "요"는 떼지 않음(여보세요→여보세 같은 오류 방지)
STOP = set("네 예 어 아 음 그 저 이 그냥 뭐 좀 그거 이거 저거 그런 이런 그래서 그러면 그럼 근데 그리고 아니 있 거 게 것 수 때 더 또 제 내 너무 막 진짜 이제 일단 지금 오늘 먼저 숫자".split())
URGENT = ["지금", "오늘", "먼저", "일단", "이제", "바로", "빨리", "당장"]  # 연구에서 말한 재촉 단어 (따로 비율만 계산)
def tok(t):
    out_ = []
    for w in t.split():
        for j in JOSA:
            if len(w) > len(j) + 1 and w.endswith(j):
                w = w[: -len(j)]
                break
        if len(w) >= 2 and w not in STOP:
            out_.append(w)
    return out_
y = (d["class"] == "vishing").astype(int).values
groups = d["relation_group_id"].values
prep = {"used_rows": int(len(d)), "scam": int(y.sum()), "normal": int((1 - y).sum()),
        "median_chars_scam": int(d.loc[y == 1, "clean"].str.len().median()),
        "median_chars_normal": int(d.loc[y == 0, "clean"].str.len().median())}

# 6) 단어 빈도 표 (통화 5건 이상에 나온 단어만)
vec = CountVectorizer(tokenizer=tok, preprocessor=None, lowercase=False, token_pattern=None, min_df=5, binary=True)
X = vec.fit_transform(d["clean"])
vocab = np.array(vec.get_feature_names_out())
prep["vocab"] = int(len(vocab))

# ---------- ④⑤ 특징 발견 ----------
pres_s = np.asarray(X[y == 1].mean(axis=0)).ravel()   # 사기 통화 중 그 단어가 나온 비율
pres_n = np.asarray(X[y == 0].mean(axis=0)).ravel()
lo = np.log((pres_s * y.sum() + 1) / ((1 - pres_s) * y.sum() + 1)) - np.log((pres_n * (1 - y).sum() + 1) / ((1 - pres_n) * (1 - y).sum() + 1))
mask = pres_s >= 0.15
idx = np.argsort(-lo * mask)[:16]
top_words = [{"w": vocab[i], "s": round(float(pres_s[i]) * 100, 1), "n": round(float(pres_n[i]) * 100, 1)} for i in idx]

def rate(word, cls):
    sub = d.loc[y == cls, "clean"]
    return round(float(sub.map(lambda t: word in t.split()).mean()) * 100, 1)
urgent = [{"w": w, "s": rate(w, 1), "n": rate(w, 0)} for w in URGENT]

# ---------- ⑦⑧⑨ 모델 비교 (10겹, 관련 통화는 같은 묶음에) ----------
models = {
    "로지스틱 회귀": LogisticRegression(max_iter=2000, C=1.0),
    "나이브 베이즈": MultinomialNB(),
    "랜덤 포레스트": RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
}
cv = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
res, cms = [], {}
for name, m in models.items():
    prob = np.zeros(len(y)); pred = np.zeros(len(y), dtype=int)
    for tr, te in cv.split(X, y, groups):
        v = CountVectorizer(tokenizer=tok, lowercase=False, token_pattern=None, min_df=5, binary=True)
        Xtr = v.fit_transform(d["clean"].iloc[tr]); Xte = v.transform(d["clean"].iloc[te])  # 단어 목록도 학습 묶음에서만 만듦
        m.fit(Xtr, y[tr]); prob[te] = m.predict_proba(Xte)[:, 1]; pred[te] = (prob[te] >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    res.append({"name": name, "ca": round(accuracy_score(y, pred), 3), "auc": round(roc_auc_score(y, prob), 4), "f1": round(f1_score(y, pred), 3)})
    cms[name] = {"tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn)}

# 전체 데이터로 로지스틱 회귀를 학습해 단어별 가중치 확인 (판단 이유 설명용)
lr = LogisticRegression(max_iter=2000).fit(X, y)
coef = lr.coef_[0]
lr_top = [{"w": vocab[i], "coef": round(float(coef[i]), 2)} for i in np.argsort(-coef)[:12]]
lr_neg = [{"w": vocab[i], "coef": round(float(coef[i]), 2)} for i in np.argsort(coef)[:8]]

result = {"structure": structure, "prep": prep, "top_words": top_words, "urgent": urgent,
          "models": res, "confusion": cms, "lr_top": lr_top, "lr_neg": lr_neg}
json.dump(result, open(out + "/results.json", "w"), ensure_ascii=False, indent=1)
pd.DataFrame(res).to_csv(out + "/model_comparison.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(top_words).rename(columns={"w": "단어", "s": "사기통화_비율(%)", "n": "정상통화_비율(%)"}).to_csv(out + "/top_words.csv", index=False, encoding="utf-8-sig")
print(json.dumps(result, ensure_ascii=False, indent=1))

# ---------- 추가 시험: 중고거래 메시지에도 통할까? ----------
used = {
  "사기 의심": "아이패드 프로 반값에 팝니다. 다른 분도 연락 와서 10분 안에 입금하셔야 해요. 안전결제는 수수료 때문에 안 돼요. 군인이라 직거래가 힘들어서 택배로만 보내드려요. 이 링크로 들어가서 결제해 주세요. 신분증 사진 보내드릴 테니 믿고 입금하세요.",
  "애매한 거래": "콘서트 티켓 양도해요. 오늘까지만 이 가격이에요. 직거래는 어렵고 택배로 보내드려요. 카톡 아이디 알려드릴게요. 안전결제 가능해요.",
  "정상 거래": "에어팟 프로 판매해요. 박스랑 영수증 다 있어요. 주말에 역 앞에서 직거래 가능하고, 안전결제도 돼요. 천천히 생각해 보시고 연락 주세요.",
}
transfer = {k: round(float(lr.predict_proba(vec.transform([clean(t)]))[0, 1]), 3) for k, t in used.items()}
result["transfer"] = transfer
json.dump(result, open(out + "/results.json", "w"), ensure_ascii=False, indent=1)
print("TRANSFER", transfer)
