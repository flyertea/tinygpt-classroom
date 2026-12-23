"""試用權重，例如 python predict.py '放學後，' --temperature 0.8。"""
from train import ROOT, generate, restore
import argparse

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prompt", nargs="?", default="下雨天，小明出門前會帶")
    cli.add_argument("--folder", default=ROOT/"example")
    cli.add_argument("--initial", action="store_true")
    cli.add_argument("--temperature", type=float, default=1.0)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    if not 0.1 <= args.temperature <= 2:
        cli.error("temperature 應介乎 0.1 和 2")
    try:
        result = generate(restore(args.folder, args.initial), args.prompt, args.temperature, args.seed)
    except ValueError as error:
        cli.error(str(error))
    print(f"步數 {result['step']}，輸入編號 {result['ids']}")
    print(result['text'])
    for row in result['trace']:
        top = '  '.join(f"{t} {p:.2%}" for t,p in row['top'][:3])
        print(f"選中 {row['token']}　候選：{top}")
