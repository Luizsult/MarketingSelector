"""CLI entry point for MarketingSelector."""

from __future__ import annotations

import sys
from pathlib import Path

import click
import yaml

from core.game_solver import solve_game
from core.mcdm_solver import run_mcdm
from core.models import AnalysisConfig, AnalysisResult, GameConfig, Channel, CriteriaWeights


# Config loading

def _load_config(config_path: Path) -> AnalysisConfig:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    channels = [Channel(**ch) for ch in raw["channels"]]
    weights = CriteriaWeights(**raw.get("weights", {}))

    game_path = config_path.parent / "game_scenarios.yaml"
    game_raw = yaml.safe_load(game_path.read_text(encoding="utf-8"))
    game = GameConfig(
        our_strategies=game_raw["our_strategies"],
        competitor_strategies=game_raw["competitor_strategies"],
        payoff_matrix=game_raw["payoff_matrix"],
    )
    return AnalysisConfig(channels=channels, weights=weights, game=game)


# Interactive input

def _prompt_weights(defaults: CriteriaWeights) -> CriteriaWeights:
    click.echo("\n  Веса критериев (Enter = оставить дефолт)")
    click.echo("  Будут нормализованы автоматически.\n")

    fields = [
        ("reach",           "Охват аудитории",  defaults.reach),
        ("ctr",             "CTR",               defaults.ctr),
        ("conversion_rate", "Конверсия",         defaults.conversion_rate),
        ("brand_awareness", "Brand awareness",   defaults.brand_awareness),
        ("cost_efficiency", "Эффективность CPC", defaults.cost_efficiency),
    ]
    values: dict[str, float] = {}
    for key, label, default in fields:
        val = click.prompt(f"  {label}", default=round(default, 2), type=float)
        if val < 0:
            click.echo("  Вес не может быть отрицательным, использую 0.")
            val = 0.0
        values[key] = val

    return CriteriaWeights(**values)


def _prompt_channels(defaults: list[Channel]) -> list[Channel]:
    click.echo("\n  Каналы (Enter = оставить текущее значение)\n")

    click.echo("\n  Текущие каналы:")
    for i, ch in enumerate(defaults, 1):
        click.echo(
            f"  {i}. {ch.name:<18} охват={ch.reach}M  CTR={ch.ctr:.3f}"
            f"  conv={ch.conversion_rate:.3f}  CPC={ch.cost_per_click}₽"
        )

    if not click.confirm("\n  Редактировать параметры каналов?", default=False):
        return defaults

    channels: list[Channel] = []
    for ch in defaults:
        click.echo(f"\n     {ch.name}   ")
        reach = click.prompt("    Охват (млн)", default=ch.reach, type=float)
        ctr   = click.prompt("    CTR [0..1]", default=ch.ctr, type=float)
        conv  = click.prompt("    Конверсия [0..1]", default=ch.conversion_rate, type=float)
        aw    = click.prompt("    Brand awareness [0..1]", default=ch.brand_awareness, type=float)
        cpc   = click.prompt("    CPC (руб)", default=ch.cost_per_click, type=float)
        channels.append(Channel(
            name=ch.name, reach=reach, ctr=ctr,
            conversion_rate=conv, brand_awareness=aw, cost_per_click=cpc,
        ))
    return channels


def _prompt_game(defaults: GameConfig) -> GameConfig:
    click.echo("\n  Матрица выигрышей (доля рынка, п.п.)\n")
    click.echo("\n  Наши стратегии:         " + ", ".join(defaults.our_strategies))
    click.echo("  Стратегии конкурента:   " + ", ".join(defaults.competitor_strategies))

    click.echo("\n  Текущая матрица:")
    header = " " * 22 + "  ".join(f"{s[:10]:<10}" for s in defaults.competitor_strategies)
    click.echo("  " + header)
    for row_name, row in zip(defaults.our_strategies, defaults.payoff_matrix):
        cells = "  ".join(f"{v:+.1f}      " for v in row)
        click.echo(f"  {row_name:<20}  {cells}")

    if not click.confirm("\n  Изменить значения матрицы?", default=False):
        return defaults

    new_matrix: list[list[float]] = []
    for i, row_name in enumerate(defaults.our_strategies):
        new_row: list[float] = []
        for j, col_name in enumerate(defaults.competitor_strategies):
            val = click.prompt(
                f"    [{row_name}] vs [{col_name}]",
                default=defaults.payoff_matrix[i][j],
                type=float,
            )
            new_row.append(val)
        new_matrix.append(new_row)

    return GameConfig(
        our_strategies=defaults.our_strategies,
        competitor_strategies=defaults.competitor_strategies,
        payoff_matrix=new_matrix,
    )


def _interactive_config(base: AnalysisConfig) -> AnalysisConfig:
    click.echo("\n  MarketingSelector — интерактивный режим\n")

    weights = _prompt_weights(base.weights)
    game    = _prompt_game(base.game)

    return AnalysisConfig(channels=base.channels, weights=weights, game=game)


# Analysis

def _run_analysis(cfg: AnalysisConfig) -> AnalysisResult:
    mcdm_result = run_mcdm(cfg.channels, cfg.weights)
    game_result = solve_game(cfg.game)
    return AnalysisResult(
        mcdm=mcdm_result,
        game=game_result,
        top_channel=mcdm_result.ranking[0],
        recommended_budget_strategy=game_result.recommended_strategy,
    )


# Output

def _print_mcdm(result: AnalysisResult, verbose: bool) -> None:
    click.echo("\n  MCDM/TOPSIS — Ранжирование каналов\n")
    names, scores = result.mcdm.channel_names, result.mcdm.scores
    click.echo(f"\n{'Канал':<20} {'Оценка TOPSIS':>14}  {'Ранг':>5}\n")
    for rank, name in enumerate(result.mcdm.ranking, 1):
        idx = names.index(name)
        click.echo(f"{name:<20} {scores[idx]:>14.4f}  {rank:>5}")

    if verbose:
        click.echo(f"\n{'Канал':<20} {'d+':<12} {'d-':<12}\n")
        for i, name in enumerate(names):
            click.echo(
                f"{name:<20} "
                f"{result.mcdm.distances_to_ideal[i]:<12.4f} "
                f"{result.mcdm.distances_to_anti_ideal[i]:<12.4f}"
            )


def _print_game(result: AnalysisResult, verbose: bool) -> None:
    click.echo("\n  Игра с конкурентами — Nash-равновесие\n")
    click.echo(f"\n  Ценность игры (market share pts): {result.game.game_value:+.4f}")
    click.echo(f"\n  Рекомендуемая стратегия: {result.game.recommended_strategy}")

    click.echo("\n  Смешанная стратегия (мы):")
    for name, prob in zip(result.game.our_strategy_names, result.game.row_strategy):
        bar = "█" * int(prob * 30)
        click.echo(f"    {name:<25} {prob:.3f}  {bar}")

    if verbose:
        click.echo("\n  Смешанная стратегия (конкурент):")
        for name, prob in zip(result.game.competitor_strategy_names, result.game.col_strategy):
            bar = "█" * int(prob * 30)
            click.echo(f"    {name:<25} {prob:.3f}  {bar}")


# CLI

@click.command()
@click.option(
    "--config", "config_path",
    default="config/channels.yaml", show_default=True,
    type=click.Path(exists=True, path_type=Path),
    help="Путь к YAML-конфигу каналов",
)
@click.option(
    "--interactive", "-i", is_flag=True,
    help="Задать параметры вручную в консоли",
)
@click.option("--verbose", "-v", is_flag=True, help="Расширенный вывод")
@click.option(
    "--output", "-o",
    type=click.Path(path_type=Path), default=None,
    help="Сохранить результат в JSON-файл",
)
def main(config_path: Path, interactive: bool, verbose: bool, output: Path | None) -> None:
    """MarketingSelector — ранжирование каналов (TOPSIS) + стратегия бюджета (Nash)."""
    try:
        cfg = _load_config(config_path)
    except Exception as exc:
        click.echo(f"[ERROR] Не удалось загрузить конфиг: {exc}", err=True)
        sys.exit(1)

    if interactive:
        try:
            cfg = _interactive_config(cfg)
        except click.Abort:
            click.echo("\nОтменено.")
            sys.exit(0)

    try:
        result = _run_analysis(cfg)
    except Exception as exc:
        click.echo(f"[ERROR] Ошибка вычислений: {exc}", err=True)
        sys.exit(1)

    _print_mcdm(result, verbose)
    _print_game(result, verbose)

    click.echo(f"\n  Лучший канал:      {result.top_channel}")
    click.echo(f"  Стратегия бюджета: {result.recommended_budget_strategy}\n")

    if output:
        output.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        click.echo(f"Результат сохранён в {output}")


if __name__ == "__main__":
    main()