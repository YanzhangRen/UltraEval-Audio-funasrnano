"""
比较两个评测跑次的每条样本差异
用法：python compare_runs.py <jsonl_A> <jsonl_B> [--top N]

示例：
  python compare_runs.py \
    res/fun_asr_nano/WenetSpeech-test-meeting/2026-03-03_15-26-53.jsonl \
    res/fun_asr_nano/WenetSpeech-test-meeting/2026-03-03_20-53-39.jsonl \
    --top 20
"""

import argparse
import json
from pathlib import Path


def load_eval_records(jsonl_path: str) -> dict:
    """从 jsonl 中读取 eval 条目，返回 {id: {pred, ref, cer%}} 的字典"""
    records = {}
    with open(jsonl_path) as f:
        for line in f:
            entry = json.loads(line)
            if entry["type"] == "eval":
                records[entry["id"]] = entry["data"]
    return records


def load_inference_records(jsonl_path: str) -> dict:
    """从 jsonl 中读取 inference 条目，返回 {id: text} 的字典"""
    records = {}
    with open(jsonl_path) as f:
        for line in f:
            entry = json.loads(line)
            if entry["type"] == "post_process":
                records[entry["id"]] = entry["data"]["content"]
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file_a", help="基线 jsonl 文件路径")
    parser.add_argument("file_b", help="对比 jsonl 文件路径")
    parser.add_argument("--top", type=int, default=30, help="显示差异最大的前 N 条（默认 30）")
    parser.add_argument("--worse_only", action="store_true", help="只显示 B 比 A 差的条目")
    parser.add_argument("--better_only", action="store_true", help="只显示 B 比 A 好的条目")
    args = parser.parse_args()

    eval_a = load_eval_records(args.file_a)
    eval_b = load_eval_records(args.file_b)
    infer_a = load_inference_records(args.file_a)
    infer_b = load_inference_records(args.file_b)

    common_ids = sorted(set(eval_a) & set(eval_b))
    print(f"A: {args.file_a}  ({len(eval_a)} 条)")
    print(f"B: {args.file_b}  ({len(eval_b)} 条)")
    print(f"共同样本数: {len(common_ids)}\n")

    # 统计汇总
    cer_a_list = [eval_a[i]["cer%"] for i in common_ids]
    cer_b_list = [eval_b[i]["cer%"] for i in common_ids]
    avg_a = sum(cer_a_list) / len(cer_a_list)
    avg_b = sum(cer_b_list) / len(cer_b_list)
    worse = sum(1 for a, b in zip(cer_a_list, cer_b_list) if b > a)
    better = sum(1 for a, b in zip(cer_a_list, cer_b_list) if b < a)
    same = sum(1 for a, b in zip(cer_a_list, cer_b_list) if b == a)
    print(f"平均 CER  A: {avg_a:.3f}%   B: {avg_b:.3f}%   变化: {avg_b - avg_a:+.3f}%")
    print(f"B 比 A 差 (CER 增大): {worse} 条")
    print(f"B 比 A 好 (CER 减小): {better} 条")
    print(f"无变化:               {same} 条\n")

    # 按差值排序
    diffs = []
    for i in common_ids:
        delta = eval_b[i]["cer%"] - eval_a[i]["cer%"]
        diffs.append((i, delta, eval_a[i], eval_b[i]))

    if args.worse_only:
        diffs = [(i, d, a, b) for i, d, a, b in diffs if d > 0]
        diffs.sort(key=lambda x: -x[1])
    elif args.better_only:
        diffs = [(i, d, a, b) for i, d, a, b in diffs if d < 0]
        diffs.sort(key=lambda x: x[1])
    else:
        diffs.sort(key=lambda x: -abs(x[1]))

    print(f"{'=' * 80}")
    print(f"差异最大的前 {args.top} 条（delta = B.CER - A.CER）")
    print(f"{'=' * 80}\n")

    for idx, (sample_id, delta, rec_a, rec_b) in enumerate(diffs[: args.top]):
        sign = "↑变差" if delta > 0 else ("↓变好" if delta < 0 else "持平")
        print(f"[{idx+1}] sample_id={sample_id}  A.CER={rec_a['cer%']:.1f}%  B.CER={rec_b['cer%']:.1f}%  delta={delta:+.1f}%  {sign}")
        print(f"  REF : {rec_a['ref']}")
        print(f"  A识别: {infer_a.get(sample_id, '(无)')}")
        print(f"  B识别: {infer_b.get(sample_id, '(无)')}")
        print()


if __name__ == "__main__":
    main()