"""논문 비교 구도(비슬라이싱 / 정적 / AI) 3자 비교 시뮬레이터 페이지를 만든다.

입력: viewer/out/replay.html (export_replay 결과, 정책 9개 재생 기록) + results/stage3 결과 CSV
출력: viewer/out/compare3.html
  - 칸 3개: ① 비슬라이싱 ② 정적 슬라이싱(B 기본, A·E 선택) ③ AI 동적(PPO v2 기본, v1 선택)
  - 위쪽 표: 정상·중간1·중간2·고부하 전체 실험 결과 (AI 는 학습 시드 3개 평균 [최소~최대])
사용법: python -m stage2_ran.tactical.build_compare3
"""
import json
import os
import re

from .load_curve import AI, load_table

SRC, DST, TPL = "viewer/out/replay.html", "viewer/out/compare3.html", "viewer/replay_template.html"
KEEP = {"non_slicing": "비슬라이싱 (라운드로빈)", "static_B": "정적 B [3,4,16,4]", "static_A": "정적 A [2,4,17,4]",
        "static_E": "정적 E [4,5,16,2]", "ppo_v2": "AI PPO v2 (학습 시드 10)", "ppo": "AI PPO v1 (원저자 코드 그대로)"}
LOADS = [("normal", "정상 13대"), ("mid1", "중간1 18대"), ("mid2", "중간2 22대"), ("high", "고부하 25대")]
ROWS = [("non_slicing", "① 비슬라이싱"), ("static_A", "② 정적 A"), ("static_B", "② 정적 B"), ("static_E", "② 정적 E"),
        ("AI_mean", "③ AI 동적 (학습 시드 3개 평균)")]


def summary():
    e2, ep = load_table()
    m = e2.groupby(["policy", "load"])[["hp_violation", "normal_violation"]].mean()
    seed = ep[ep.policy.isin(AI)].groupby(["policy", "load"])[["hp_violation", "normal_violation"]].mean()
    n = ep.groupby("load").episode.nunique()
    rows = []
    for key, label in ROWS:
        vals = {}
        for l, _ in LOADS:
            if (key, l) not in m.index:
                continue
            v = {"hp": float(m.loc[(key, l), "hp_violation"]), "nm": float(m.loc[(key, l), "normal_violation"])}
            if key == "AI_mean":
                s = seed.xs(l, level="load")
                v["hp_rng"] = [float(s.hp_violation.min()), float(s.hp_violation.max())]
                v["nm_rng"] = [float(s.normal_violation.min()), float(s.normal_violation.max())]
            vals[l] = v
        rows.append({"label": label, "ai": key == "AI_mean", "values": vals})
    note = (f"에피소드 수: 정상·고부하 {n['normal']}개(시험 110~149 + 독립 시험 150~189), 중간1·중간2 {n['mid1']}개씩, "
            "각 시험 시드 3 평균. AI 괄호는 학습 시드 10·20·30의 최소~최대. AI는 정상·고부하로만 학습해 중간 단계는 학습하지 않은 부하.")
    return {"loads": [{"key": k, "label": lab} for k, lab in LOADS], "rows": rows, "note": note}


def main():
    html = open(SRC, encoding="utf-8").read()
    mt = re.search(r"const D = (\{.*?\});\nconst COLORS", html, re.S)
    if not mt:
        raise SystemExit(f"{SRC} 에서 재생 데이터를 찾지 못했어요. export_replay 를 먼저 실행하세요.")
    D = json.loads(mt.group(1))
    for e in D["episodes"]:
        e["policies"] = {k: dict(v, label=KEEP[k]) for k, v in e["policies"].items() if k in KEEP}
    D["meta"]["mode"] = "compare3"
    D["meta"]["ainote"] = ("③ 칸의 재생은 PPO v2 학습 시드 10 모델이에요. 학습 시드 3개 중 결과가 가장 좋았던 모델이라, "
                           "AI 전체 성능은 아래 표의 시드 3개 평균과 범위를 함께 보세요.")
    D["summary"] = summary()
    tpl = open(TPL, encoding="utf-8").read()
    out = tpl.replace("/*__REPLAY_DATA__*/null", json.dumps(D, ensure_ascii=False, separators=(",", ":")))
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    open(DST, "w", encoding="utf-8").write(out)
    print(f"완료: {DST} ({os.path.getsize(DST) / 1e6:.1f} MB), 에피소드 {[e['episode'] for e in D['episodes']]}, "
          f"정책 {sorted(D['episodes'][0]['policies'])}")


if __name__ == "__main__":
    main()
