"""Generate the README from the two verified MDKAT-Plus runs."""
import json
from pathlib import Path
from verify import check


def metrics(row):
    return f"{100*row['acc']:.2f} | {row['weighted_f1']:.4f} | {row['mae']:.4f} | {row['pearson']:.4f}"


def plot():
    """Render two line charts without any external plotting dependencies."""
    import xml.etree.ElementTree as ET

    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 960 335",
                     width="960", height="335", role="img")
    ET.SubElement(svg, "title").text = "Three-class accuracy and MAE versus target masking rate"
    ET.SubElement(svg, "rect", width="960", height="335", fill="#f7f9fc", rx="12")

    def label(x, y, value, size=14, color="#46596d", anchor="middle", weight="400"):
        node = ET.SubElement(svg, "text", x=str(x), y=str(y), fill=color,
                             style=f"font: {weight} {size}px Arial,sans-serif", **{"text-anchor": anchor})
        node.text = str(value)

    series = {}
    for index, (tag, color) in enumerate((("mosi", "#1559b7"), ("mosei", "#b04512"))):
        summary = json.loads(Path(f"results/{tag}_benchmark.json").read_text())["summary"]
        series[color] = [summary[r]["plus"] for r in sorted(summary, key=float)]
        label(729 + index * 123, 30, "CMU-" + tag.upper(), 15, color, weight="700")
    label(28, 30, "MDKAT-Plus  /  Missing-modality evaluation", 18, "#152d45", "start", "700")
    for left, key, title, low, step, scale in (
        (65, "acc", "Three-class accuracy (%)", 55, 5, 100),
        (535, "mae", "Mean absolute error", 0.4, 0.2, 1)
    ):
        label(left, 68, title, 16, "#152d45", "start", "700")
        for j in range(6):
            y = 260 - 34*j
            label(left - 11, y+5, f"{low + j*step:g}", anchor="end")
            ET.SubElement(svg, "path", d=f"M{left} {y}h387", stroke="#d4dfe9")
        for j in range(0, 11, 2):
            label(left + j*38.7, 283, j*10)
        label(left+193, 314, "Target masking rate (%)")
        for color, values in series.items():
            points = [(left+38.7*i, 260 - (v[key]*scale-low)*34/step) for i,v in enumerate(values)]
            coords = " ".join(f"{x:.2f},{y:.2f}" for x,y in points)
            ET.SubElement(svg, "polyline", points=coords, fill="none", stroke=color, **{"stroke-width":"3"})
            for i,(x,y) in enumerate(points):
                ET.SubElement(svg, "circle", cx=f"{x:.2f}", cy=f"{y:.2f}", r="4", fill=color)
    Path("assets").mkdir(exist_ok=True)
    ET.indent(svg)
    Path("assets/robustness.svg").write_bytes(ET.tostring(svg, encoding="utf-8"))


def main():
    lines = ["| 数据集 | 完整 ACC ↑ | 加权 F1 ↑ | MAE ↓ | Corr ↑ | 50% ACC ↑ | 加权 F1 ↑ | MAE ↓ | Corr ↑ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    details = []
    for tag in ("mosi", "mosei"):
        check(tag)
        path = Path(f"results/{tag}_benchmark.json")
        summary = json.loads(path.read_text())["summary"]
        info = json.loads(Path(f"results/{tag}_plus.json").read_text())["data_info"]
        counts = " / ".join(str(info[k]) for k in ("n_train","n_valid","n_test"))
        name = "CMU-" + tag.upper()
        lines.append(f"| {name} | {metrics(summary['0']['plus'])} | {metrics(summary['0.5']['plus'])} |")
        details.extend([f"<details><summary>{name} 全部缺失率</summary>", "",
                        f"训练 / 验证 / 测试样本数为 {counts}。[逐条件记录]({path.as_posix()})", "",
                        "| 目标缺失率 | ACC ↑ | 加权 F1 ↑ | MAE ↓ | Corr ↑ |","|---|---:|---:|---:|---:|"])
        for rate, row in summary.items():
            details.append(f"| {float(rate):.0%} | {metrics(row['plus'])} |")
        details.extend(["","</details>",""])
    from plot_patterns import plot_patterns
    pattern_rows = plot_patterns()
    plot()
    details[:0] = [
        "### 七种模态缺失下的预测表现", "",
        "上排包含文本缺失，下排保留完整文本。A、V、T 分别表示被遮蔽的音频、视觉和文本。红色圆点为 MOSI，蓝色三角为 MOSEI。每排共用纵轴范围，上下排刻度不同。", "",
        "![七种缺失组合下两个数据集的三分类准确率](assets/patterns.svg)", "",
        "**目标缺失率为 50% 时的三分类准确率**（每项取三组遮蔽种子的均值）", "",
        "| 被遮蔽模态 | CMU-MOSI | CMU-MOSEI |", "|---|---:|---:|", *pattern_rows, "",
        "<details><summary>查看平均绝对误差、加权 F1 和 Pearson 相关系数</summary>", "",
        "![七种缺失组合的 MAE](assets/patterns_mae.svg)", "",
        "![七种缺失组合的加权 F1](assets/patterns_extra.svg)", "",
        "![七种缺失组合的 Pearson 相关系数](assets/patterns_corr.svg)", "",
        "</details>", "", "### 七种组合的平均表现", "",
        "![两个数据集在各档缺失率下的准确率与平均绝对误差](assets/robustness.svg)", "",
    ]
    path = Path("README.md")
    text = path.read_text("utf8")
    start = text.index("<!-- tables -->") + len("<!-- tables -->")
    path.write_text(text[:start] + "\n\n" + "\n".join(lines + [""] + details) +
                    "\n" + text[text.index("ACC 是负面"):], encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()

