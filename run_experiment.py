"""Train and evaluate the Divvy departure forecasts from the monthly trip files."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from src.configuration import load_config
from src.project import DEFAULT_CONFIG, resolve_project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, help="指定本次结果目录；必须为空")
    parser.add_argument("--check", action="store_true", help="只检查配置和月度文件是否齐全")
    args = parser.parse_args()
    config = load_config(args.config)
    from src.experiment import source_paths, run_experiment
    paths = source_paths(config)
    if args.check:
        print(f"配置有效，{len(paths)} 个月度文件齐全。")
        return
    destination = (resolve_project_path(args.output_dir) if args.output_dir else
                   resolve_project_path(config["paths"]["outputs"]) / datetime.now().strftime("%Y%m%d_%H%M%S"))
    raw = resolve_project_path(config["paths"]["raw"])
    if destination == raw or raw in destination.parents or destination in raw.parents:
        raise ValueError("结果目录不能与原始数据目录重叠")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"结果目录已有文件，请使用一个空目录：{destination}")
    destination.mkdir(parents=True, exist_ok=True)
    run_experiment(config, destination)
    print(f"运行完成，结果保存在：{destination}", flush=True)


if __name__ == "__main__":
    main()
