"""CLI 入口 - 深度报告生成工具"""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

load_dotenv()

app = typer.Typer(
    name="deepresearch",
    help="深度报告拆解多Agent系统 - 基于LangGraph + 智谱GLM-5",
)
console = Console()

# 节点名称映射（中文显示）
NODE_LABELS = {
    "research": "🔍 Research Agent - 资料搜集",
    "outline": "📋 Outline Agent - 大纲规划",
    "writer": "✍️ Writer Agent - 章节撰写",
    "review": "🔍 Review Agent - 审校检查",
    "integrate": "📄 Integration Agent - 报告整合",
}


@app.command()
def generate(
    topic: str = typer.Argument(help="报告主题"),
    output: Path | None = typer.Option(None, "-o", "--output", help="输出文件路径"),
    stream: bool = typer.Option(True, "--stream/--no-stream", help="是否流式显示进度"),
):
    """生成深度研究报告"""
    console.print(Panel(
        f"[bold cyan]主题:[/bold cyan] {topic}",
        title="DeepResearch 深度报告生成",
        border_style="cyan",
    ))

    if not stream:
        _run_sync(topic, output)
    else:
        _run_stream(topic, output)


def _run_stream(topic: str, output: Path | None):
    """流式运行，实时显示各 Agent 进度"""
    from deepresearch.graph import stream_research

    final_report = ""
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("初始化工作流...", total=None)

        for event in stream_research(topic):
            for node_name, node_state in event.items():
                label = NODE_LABELS.get(node_name, node_name)
                progress.update(task, description=f"{label} 处理中...")

                if node_name == "research":
                    console.print(f"\n[green]✓[/green] {label} - 完成")
                    sources = len(node_state.get("search_results", []))
                    console.print(f"  搜集到 [bold]{sources}[/bold] 条资料")

                elif node_name == "outline":
                    sections = node_state.get("outline", [])
                    console.print(f"\n[green]✓[/green] {label} - 完成")
                    console.print(f"  生成 [bold]{len(sections)}[/bold] 个章节")
                    for s in sections:
                        console.print(f"    [dim]{s['section_id']}. {s['title']}[/dim]")

                elif node_name == "writer":
                    sections_count = len(node_state.get("completed_sections", []))
                    if sections_count > 0:
                        console.print(f"\n[green]✓[/green] {label} - 完成 ({sections_count} 个章节)")

                elif node_name == "review":
                    approved = node_state.get("review_approved", False)
                    iteration = node_state.get("iteration_count", 0)
                    if approved:
                        console.print(f"\n[green]✓[/green] {label} - [bold green]审校通过[/bold green]")
                    else:
                        revision = node_state.get("revision_needed", [])
                        console.print(
                            f"\n[yellow]⟳[/yellow] {label} - "
                            f"第 {iteration} 轮审校，需修改章节: {revision}"
                        )

                elif node_name == "integrate":
                    final_report = node_state.get("final_report", "")
                    console.print(f"\n[green]✓[/green] {label} - 完成")

    if final_report:
        console.print("\n" + "=" * 60)
        console.print(Markdown(final_report))
        console.print("=" * 60)

        if output:
            output.write_text(final_report, encoding="utf-8")
            console.print(f"\n[green]报告已保存至: {output}[/green]")


def _run_sync(topic: str, output: Path | None):
    """同步运行"""
    from deepresearch.graph import run_research

    console.print("[dim]正在生成报告...[/dim]\n")
    report = run_research(topic)

    console.print(Markdown(report))

    if output:
        output.write_text(report, encoding="utf-8")
        console.print(f"\n[green]报告已保存至: {output}[/green]")


@app.command()
def agents():
    """显示工作流中的 Agent 列表"""
    console.print(Panel(
        "[bold]DeepResearch Agent 架构[/bold]\n\n"
        "[cyan]1. Research Agent[/cyan] - 搜索收集资料\n"
        "   使用智谱Web Search API，多维度搜索主题\n\n"
        "[cyan]2. Outline Agent[/cyan] - 生成报告大纲\n"
        "   分析研究资料，规划4-6个章节\n\n"
        "[cyan]3. Writer Agent(s)[/cyan] - 并行撰写章节\n"
        "   每个Agent负责一个章节，并行执行\n\n"
        "[cyan]4. Review Agent[/cyan] - 审校优化\n"
        "   检查内容准确性、逻辑连贯性\n\n"
        "[cyan]5. Integration Agent[/cyan] - 整合最终报告\n"
        "   合并章节、添加摘要和结论",
        border_style="cyan",
    ))


if __name__ == "__main__":
    app()
