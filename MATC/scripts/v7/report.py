"""Read completed V7 task reports on CPU without importing the trainer."""

import json


def percent(value):
    return "n/a" if value is None else f"{100 * value:.2f}"


def show(path):
    source = path / "results.json"
    if not source.is_file():
        raise SystemExit(f"Missing {source}. Wait for the first checkpoint.")
    result = json.loads(source.read_text())
    if "diagnostic_summary" not in result:
        raise SystemExit(
            "This run has no diagnostics. Start a new run with --diagnostics."
        )
    print(f"{path}   {len(result['reports'])}/{len(result['tasks'])} tasks")
    for rep in result["reports"]:
        d = rep["diagnostics"]
        print(
            f"\n{rep['task']}   warm={rep['warm']}   winner={rep['winner']}   extra tokens={d['tokens']}"
        )
        for key in ("before_text", "after_text"):
            probe = d[key]
            if "skip" in probe:
                print(key, probe["skip"])
                continue
            print(
                f"  {key:12} n={probe['images']} G={probe['draws']}  0/G={probe['zero']} G/G={probe['full']} mixed={probe['mixed']} partial={probe['constant_partial']} format_only={probe['format_only']}  correct={percent(probe['accuracy'])}% shuffled={percent(probe['shuffled_accuracy'])}% D_img={percent(probe['image_gap'])}pp"
            )
        for phase in ("text_cal", "vision_cal"):
            for kind, metrics in rep.get(phase, {}).get("gradient", {}).items():
                value = metrics["signed_snr"]
                snr = "n/a" if value is None else f"{value:.3g}"
                print(f"  {phase}/{kind}  rms={metrics['rms']:.3g} signed_snr={snr}")
        batches = rep.get("vision_cal", {}).get("batches", [])
        active = sum(
            b["sequences"] - b["zero_delta"] for b in batches if "sequences" in b
        )
        if active:
            total = sum(
                (b["sequences"] - b["zero_delta"]) * b["top10_share"]
                for b in batches
                if b.get("top10_share") is not None
            )
            print(
                f"  top10% token share={percent(total / active)}%   nonzero sequences={active}"
            )
        if not d["trials"]:
            print(
                "  No Vision trial",
                rep.get("skip") or rep.get("vision_cal", {}).get("skip"),
            )
        for name, t in d["trials"].items():
            c = t["vision_update"]
            check = t.get("audit", {})
            audit = "n/a" if not check else percent(check["delta"]) + "pp"
            print(
                f"  {name:5} gate={percent(t['gate']['delta'])}pp passed={t['passed']} audit={audit} n={check.get('images', 0)}"
            )
            print(
                f"        changed FP32={percent(c['master_fraction'])}% model={percent(c['model_fraction'])}%  same channels with pi alone={percent(t['cost']['pi']['overlap_fraction'])}% z alone={percent(t['cost']['z']['overlap_fraction'])}%"
            )
        for name, entry in d["drift"].items():
            print(
                f"  {name:14} D_z={entry['d_z']:.4g} n={entry['images']} score change={percent(entry['accuracy_delta'])}pp"
            )
    print("\nPositive candidates rejected / positive candidates")
    for name in ("gate", "audit"):
        item = result["diagnostic_summary"][name]
        fraction = (
            "n/a"
            if item["rejected_among_positive"] is None
            else percent(item["rejected_among_positive"]) + "%"
        )
        print(
            f"  {name:5} {item['positive_rejected']}/{item['positive']}   evaluated={item['evaluated']}   fraction={fraction}"
        )
