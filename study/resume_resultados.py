#!/usr/bin/env python3
"""consolida os logs de execução em CSVs de métricas, resumo e curvas."""

from __future__ import annotations
import argparse
import csv
import math
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"

LOG_FILENAME_RE = re.compile(r"(?P<experiment>E\d+)_(?P<dataset>.+)_seed(?P<seed>\d+)\.log")
FAILURE_RE = re.compile(
    r"^(?:Traceback \(most recent call last\):|Command exited with non-zero status|Command terminated by signal)",
    re.MULTILINE,
)
TEST_START_RE = re.compile(r"^>+testing[ \t]*:[ \t]*[^<\n]+<+[ \t]*$", re.MULTILINE)
FINAL_METRICS_RE = re.compile(
    rf"^mse:[ \t]*(?P<mse>{NUMBER}),[ \t]*mae:[ \t]*(?P<mae>{NUMBER})[ \t]*$",
    re.MULTILINE,
)
WALL_TIME_RE = re.compile(rf"^Wall time: (?P<wall_time>{NUMBER}) seconds$", re.MULTILINE)
PARAMS_RE = re.compile(r"^Total trainable parameters: (?P<params>\d+)$", re.MULTILINE)
TOTAL_PARAMS_RE = re.compile(r"^Total parameters:[^\n]*$", re.MULTILINE)
EXPERIMENT_ARG_RE = re.compile(r"^Namespace\(.*\bexperiment=['\"](?P<experiment>[^'\"]+)['\"][,)]", re.MULTILINE)
LEGACY_TRAINABLE_MODEL_RE = re.compile(r"^Namespace\(.*\bmodel='SimpleTM'.*\brequires_grad=True[,)]", re.MULTILINE)
SEED_ARG_RE = re.compile(r"^Namespace\(.*\bfix_seed=(?P<seed>\d+)[,)]", re.MULTILINE)
EPOCHS_ARG_RE = re.compile(r"^Namespace\(.*\btrain_epochs=(?P<train_epochs>\d+)[,)]", re.MULTILINE)
EPOCH_TIME_RE = re.compile(rf"^Epoch: (?P<epoch>\d+) cost time: (?P<time>{NUMBER})$")
EPOCH_LOSSES_RE = re.compile(
    rf"^Epoch: (?P<epoch>\d+), Steps: \d+ \| "
    rf"Train Loss: (?P<train>{NUMBER}) Vali Loss: (?P<val>{NUMBER}) Test Loss: (?P<test>{NUMBER})$"
)

# GNU time registra centésimos de segundo, margem pequena evita falsos positivos por arredondamento.
WALL_TIME_TOLERANCE_S = 0.01

METRICS_FIELDS = (
    "experiment",
    "dataset",
    "seed",
    "mse",
    "mae",
    "total_params",
    "trainable_params",
    "epochs_run",
    "best_epoch",
    "best_val_loss",
    "mean_epoch_time_s",
    "total_epoch_time_s",
    "wall_time_s",
)
CURVE_FIELDS = (
    "experiment",
    "dataset",
    "seed",
    "epoch",
    "train_loss",
    "val_loss",
    "test_loss",
    "epoch_time_s",
)
AGGREGATES = {
    "mse": ("MSE", 6),
    "mae": ("MAE", 6),
    "mean_epoch_time_s": ("Tempo por época (s)", 2),
    "total_epoch_time_s": ("Soma das épocas (s)", 2),
    "wall_time_s": ("Wall time (s)", 2),
    "best_epoch": ("Melhor época", 2),
    "epochs_run": ("Épocas executadas", 2),
}
SUMMARY_FIELDS = (
    "experiment",
    "dataset",
    "valid_runs",
    "total_params",
    "trainable_params",
    *(f"{field}_{stat}" for field in AGGREGATES for stat in ("mean", "std")),
)


@dataclass(frozen=True, order=True)
class RunId:
    experiment: str
    dataset: str
    seed: int

    @property
    def group(self) -> tuple[str, str]:
        return (self.experiment, self.dataset)


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    train_loss: float
    val_loss: float
    test_loss: float
    epoch_time_s: float


@dataclass(frozen=True)
class RunMetrics:
    experiment: str
    dataset: str
    seed: int
    mse: float
    mae: float
    total_params: int
    trainable_params: int
    epochs_run: int
    best_epoch: int
    best_val_loss: float
    mean_epoch_time_s: float
    total_epoch_time_s: float
    wall_time_s: float


def _find_unique(pattern: re.Pattern[str], text: str, label: str) -> re.Match[str]:
    """Garante exatamente uma ocorrência de `pattern` em `text`."""
    matches = list(pattern.finditer(text))
    if not matches:
        raise ValueError(f"incompleto ou inválido: falta {label}")
    if len(matches) > 1:
        raise ValueError(f"inconsistente: registro repetido de {label}")
    return matches[0]


def _parse_testing_section(testing_text: str) -> tuple[float, float, float]:
    """Extrai e valida MSE, MAE e wall time da seção final de teste."""
    if any(EPOCH_TIME_RE.match(line) or EPOCH_LOSSES_RE.match(line) for line in testing_text.splitlines()):
        raise ValueError("inconsistente: registro de época após o início do teste final")

    final_match = _find_unique(FINAL_METRICS_RE, testing_text, "MSE/MAE do teste final")
    wall_match = _find_unique(WALL_TIME_RE, testing_text, "wall time")
    if final_match.end() > wall_match.start():
        raise ValueError("inconsistente: wall time anterior ao resultado do teste final")

    mse = float(final_match.group("mse"))
    mae = float(final_match.group("mae"))
    wall_time = float(wall_match.group("wall_time"))
    if any(not math.isfinite(val) or val < 0 for val in (mse, mae, wall_time)):
        raise ValueError("inconsistente: MSE, MAE ou wall time inválido")
    return mse, mae, wall_time


def _parse_epochs(training_text: str, max_epochs: int | None) -> list[EpochRecord]:
    """Extrai e valida as métricas e tempos de cada época do treinamento."""
    epochs: list[EpochRecord] = []
    pending: tuple[int, float] | None = None
    early_stopped = False

    for line in training_text.splitlines():
        if time_match := EPOCH_TIME_RE.match(line):
            if pending is not None:
                raise ValueError(f"inconsistente: falta registro de losses da época {pending[0]}")
            epoch = int(time_match.group("epoch"))
            epoch_time = float(time_match.group("time"))
            if epoch != len(epochs) + 1:
                raise ValueError(f"inconsistente: ordem dos registros da época {epoch}")
            if not math.isfinite(epoch_time) or epoch_time < 0:
                raise ValueError(f"inconsistente: tempo inválido na época {epoch}")
            pending = (epoch, epoch_time)

        elif loss_match := EPOCH_LOSSES_RE.match(line):
            epoch = int(loss_match.group("epoch"))
            if pending is None or epoch != pending[0]:
                raise ValueError(f"inconsistente: registro de losses fora de ordem na época {epoch}")
            _, epoch_time = pending
            pending = None

            train_loss = float(loss_match.group("train"))
            val_loss = float(loss_match.group("val"))
            test_loss = float(loss_match.group("test"))
            if not all(map(math.isfinite, (train_loss, val_loss, test_loss))):
                raise ValueError(f"inconsistente: loss inválida na época {epoch}")

            epochs.append(
                EpochRecord(
                    epoch=epoch,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    test_loss=test_loss,
                    epoch_time_s=epoch_time,
                )
            )

        elif line.strip() == "Early stopping":
            early_stopped = True

    if pending is not None:
        raise ValueError(f"incompleto: falta registro de losses da época {pending[0]}")
    if not epochs:
        raise ValueError("incompleto: nenhuma época encontrada")
    if max_epochs is not None:
        if len(epochs) > max_epochs:
            raise ValueError("inconsistente: número de épocas acima do limite configurado")
        if len(epochs) < max_epochs and not early_stopped:
            raise ValueError("incompleto: terminou antes do limite de épocas sem early stopping")
    return epochs


def parse_log(path: Path, run_id: RunId) -> tuple[RunMetrics, list[dict[str, object]]]:
    """Lê e valida um arquivo de log, retornando métricas consolidadas e curvas."""
    log = path.read_text(encoding="utf-8")
    if FAILURE_RE.search(log):
        raise ValueError("incompleto: a execução registrou uma falha")

    test_start = _find_unique(TEST_START_RE, log, "início do teste final")
    training_text = log[:test_start.start()]
    testing_text = log[test_start.end():]

    mse, mae, wall_time = _parse_testing_section(testing_text)
    params = int(_find_unique(PARAMS_RE, training_text, "número de parâmetros treináveis").group("params"))
    declared_experiment = EXPERIMENT_ARG_RE.search(training_text)
    if declared_experiment and declared_experiment["experiment"] != run_id.experiment:
        raise ValueError("inconsistente: a variante no log difere do nome do arquivo")

    if (
        run_id.experiment == "E0"
        and declared_experiment is None
        and LEGACY_TRAINABLE_MODEL_RE.search(training_text)
        and not TOTAL_PARAMS_RE.search(training_text)
    ):
        # No SimpleTM original, apenas os filtros podem ser congelados por configuração.
        total_params = params
    else:
        total_record = _find_unique(TOTAL_PARAMS_RE, training_text, "número total de parâmetros")
        total_text = total_record[0].removeprefix("Total parameters:").strip()
        if not total_text.isdecimal():
            raise ValueError("inconsistente: número total de parâmetros inválido")
        total_params = int(total_text)
    if total_params < params:
        raise ValueError("inconsistente: mais parâmetros treináveis que parâmetros totais")

    if seed_match := SEED_ARG_RE.search(training_text):
        logged_seed = int(seed_match.group("seed"))
        if logged_seed != run_id.seed:
            raise ValueError(f"inconsistente: seed {logged_seed} no log e {run_id.seed} no nome")

    epochs_match = EPOCHS_ARG_RE.search(training_text)
    max_epochs = int(epochs_match.group("train_epochs")) if epochs_match else None
    epochs = _parse_epochs(training_text, max_epochs)

    total_epoch_time = math.fsum(ep.epoch_time_s for ep in epochs)
    if total_epoch_time > wall_time + WALL_TIME_TOLERANCE_S:
        raise ValueError("inconsistente: soma dos tempos por época maior que o wall time")

    best = min(epochs, key=lambda ep: ep.val_loss)
    metrics = RunMetrics(
        experiment=run_id.experiment,
        dataset=run_id.dataset,
        seed=run_id.seed,
        mse=mse,
        mae=mae,
        total_params=total_params,
        trainable_params=params,
        epochs_run=len(epochs),
        best_epoch=best.epoch,
        best_val_loss=best.val_loss,
        mean_epoch_time_s=total_epoch_time / len(epochs),
        total_epoch_time_s=total_epoch_time,
        wall_time_s=wall_time,
    )
    curves = [{"experiment": run_id.experiment, "dataset": run_id.dataset, "seed": run_id.seed, **asdict(ep)} for ep in epochs]
    return metrics, curves


def discover_logs(input_dir: Path) -> tuple[list[tuple[RunId, Path]], list[str]]:
    """Localiza logs válidos e exclui grupos com arquivos duplicados para a mesma seed."""
    paths_by_run: dict[RunId, list[Path]] = defaultdict(list)
    # Na árvore conjunta, só aceita logs nos diretórios oficiais de cada variante.
    definitive_tree = input_dir.resolve() == Path(__file__).resolve().parents[1] / "logs" or any(
        path.is_dir() and (path.name == "baseline" or re.fullmatch(r"E\d+", path.name))
        for path in input_dir.iterdir()
    )
    for path in sorted(input_dir.rglob("*.log")):
        if not path.is_file():
            continue
        if match := LOG_FILENAME_RE.fullmatch(path.name):
            if definitive_tree:
                experiment = match["experiment"]
                expected_dir = "baseline" if experiment == "E0" else experiment
                if path.parent != input_dir / expected_dir:
                    continue
            run_id = RunId(
                experiment=match.group("experiment"),
                dataset=match.group("dataset"),
                seed=int(match.group("seed")),
            )
            paths_by_run[run_id].append(path)

    unique_logs: list[tuple[RunId, Path]] = []
    issues: list[str] = []
    for run_id, paths in sorted(paths_by_run.items()):
        if len(paths) > 1:
            issues.append("duplicados (todos excluídos): " + ", ".join(map(str, paths)))
        else:
            unique_logs.append((run_id, paths[0]))
    return unique_logs, issues


def summarize_groups(groups: dict[tuple[str, str], list[tuple[RunMetrics, Path]]]) -> tuple[list[dict[str, object]], list[str]]:
    """Agrega média e desvio padrão amostral por (experimento, dataset)."""
    summary: list[dict[str, object]] = []
    issues: list[str] = []

    for (experiment, dataset), runs in sorted(groups.items()):
        row: dict[str, object] = {
            "experiment": experiment,
            "dataset": dataset,
            "valid_runs": len(runs),
        }
        for field, label in (("total_params", "totais"), ("trainable_params", "treináveis")):
            counts = {getattr(run, field) for run, _ in runs}
            row[field] = next(iter(counts)) if len(counts) == 1 else None
            if len(counts) != 1:
                details = ", ".join(f"{path}={getattr(run, field)}" for run, path in runs)
                issues.append(f"inconsistente: parâmetros {label} divergentes em {experiment}/{dataset} ({details})")

        for field in AGGREGATES:
            values = [getattr(run, field) for run, _ in runs]
            row[f"{field}_mean"] = statistics.mean(values)
            row[f"{field}_std"] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(row)

    return summary, issues


def write_csv(path: Path, fieldnames: Iterable[str], rows: Iterable[dict[str, object]]) -> None:
    """Escreve uma lista de dicionários em CSV UTF-8."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summary: list[dict[str, object]]) -> None:
    """Imprime o resumo formatado das métricas no terminal."""
    print("\nResultados consolidados (média ± desvio padrão amostral)")
    for row in summary:
        total = row["total_params"] if row["total_params"] is not None else "divergentes"
        trainable = row["trainable_params"] if row["trainable_params"] is not None else "divergentes"
        print(f"\n{row['experiment']} / {row['dataset']} | {row['valid_runs']} execuções"
              f" | parâmetros totais: {total} | treináveis: {trainable}")
        for field, (label, digits) in AGGREGATES.items():
            mean = row[f"{field}_mean"]
            std = row[f"{field}_std"]
            deviation = f"{std:.{digits}f}" if std is not None else "n/d"
            print(f"  {label:<20} {mean:.{digits}f} ± {deviation}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("logs"), help="diretório dos logs (padrão: logs)")
    parser.add_argument("--output-dir", type=Path, default=Path("results/combined"),
                        help="diretório de saída (padrão: results/combined)")
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"diretório de entrada inexistente ou inválido: {args.input_dir}")
    return args


def main() -> int:
    args = parse_args()
    unique_logs, issues = discover_logs(args.input_dir)

    metrics_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []
    groups: dict[tuple[str, str], list[tuple[RunMetrics, Path]]] = defaultdict(list)

    for run_id, path in unique_logs:
        try:
            run_metrics, epochs = parse_log(path, run_id)
        except (OSError, ValueError) as error:
            issues.append(f"{path}: {error}")
            continue

        metrics_rows.append(asdict(run_metrics))
        curve_rows.extend(epochs)
        groups[run_id.group].append((run_metrics, path))

    summary_rows, group_issues = summarize_groups(groups)
    issues.extend(group_issues)
    if not metrics_rows:
        issues.append("nenhuma execução válida encontrada")

    for issue in issues:
        print(issue, file=sys.stderr)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "metrics.csv", METRICS_FIELDS, metrics_rows)
    write_csv(args.output_dir / "summary.csv", SUMMARY_FIELDS, summary_rows)
    write_csv(args.output_dir / "learning_curves.csv", CURVE_FIELDS, curve_rows)
    print(f"{len(metrics_rows)} execuções válidas, {len(summary_rows)} grupos e {len(curve_rows)} épocas em {args.output_dir}")
    if summary_rows:
        print_summary(summary_rows)
    return int(bool(issues))


if __name__ == "__main__":
    sys.exit(main())