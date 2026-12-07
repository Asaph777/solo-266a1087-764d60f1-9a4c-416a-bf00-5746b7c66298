"""Flask 试跑页：设置微批大小与两段激活槽位上限，求最短拍计划并实际运行。

可选故障注入：选定一段与一个拍号，模拟该拍结束后设备重启
（清空该段槽位里待反传的中间结果），随后按恢复调度接着跑完整步。
"""

from flask import Flask, render_template, request, jsonify

from .data import X, y
from .pipeline import run_pipeline

DEFAULT_MB = 2
DEFAULT_LIMIT0 = 4
DEFAULT_LIMIT1 = 4
DEFAULT_LR = 0.05


def _parse_int(form, field: str, default: int) -> int:
    raw = form.get(field, "").strip()
    if raw == "":
        return default
    return int(raw)


def _parse_fault(form_or_data) -> tuple[int | None, int | None]:
    """解析故障注入参数：返回 (故障段 0/1 或 None, 故障拍号或 None)。"""
    stage_raw = str(form_or_data.get("fault_stage", "") or "").strip()
    tick_raw = str(form_or_data.get("fault_tick", "") or "").strip()
    fault_stage = int(stage_raw) if stage_raw in ("0", "1") else None
    fault_tick = int(tick_raw) if tick_raw else None
    return fault_stage, fault_tick


def validate(micro_batch_size: int, limit0: int, limit1: int) -> str | None:
    if not (2 <= micro_batch_size <= 7):
        return "微批大小必须在 2～7 之间"
    if limit0 < 1:
        return "段 0 激活槽位上限至少为 1"
    if limit1 < 1:
        return "段 1 激活槽位上限至少为 1"
    return None


def create_app() -> Flask:
    app = Flask(__name__)

    @app.route("/", methods=["GET", "POST"])
    def index():
        error = None
        result = None
        mb = DEFAULT_MB
        limit0 = DEFAULT_LIMIT0
        limit1 = DEFAULT_LIMIT1
        lr = DEFAULT_LR
        fault_stage = None
        fault_tick = None
        fault_stage_raw = ""
        fault_tick_raw = ""

        if request.method == "POST":
            fault_stage_raw = request.form.get("fault_stage", "").strip()
            fault_tick_raw = request.form.get("fault_tick", "").strip()
            try:
                mb = _parse_int(request.form, "micro_batch_size", DEFAULT_MB)
                limit0 = _parse_int(request.form, "limit0", DEFAULT_LIMIT0)
                limit1 = _parse_int(request.form, "limit1", DEFAULT_LIMIT1)
                lr = float(request.form.get("lr", str(DEFAULT_LR)).strip() or DEFAULT_LR)
                fault_stage, fault_tick = _parse_fault(request.form)
            except ValueError:
                error = "请输入合法的数字参数"
            else:
                error = validate(mb, limit0, limit1)
                if error is None and fault_stage is not None and fault_tick is None:
                    error = "注入故障时请填写故障拍号（该拍结束后设备重启）"
                if error is None:
                    try:
                        result = run_pipeline(
                            mb, limit0, limit1, lr=lr,
                            fault_stage=fault_stage, fault_tick=fault_tick,
                        )
                    except ValueError as exc:
                        error = str(exc)
        else:
            # 首次进入直接给一组默认试跑结果
            result = run_pipeline(DEFAULT_MB, DEFAULT_LIMIT0, DEFAULT_LIMIT1, lr=DEFAULT_LR)

        return render_template(
            "index.html",
            error=error,
            result=result,
            samples_x=X.tolist(),
            samples_y=y.flatten().tolist(),
            form_values={
                "micro_batch_size": mb,
                "limit0": limit0,
                "limit1": limit1,
                "lr": lr,
                "fault_stage": fault_stage_raw,
                "fault_tick": fault_tick_raw,
            },
        )

    @app.route("/api/run", methods=["POST"])
    def api_run():
        data = request.get_json(silent=True) or {}
        try:
            mb = int(data.get("micro_batch_size", DEFAULT_MB))
            limit0 = int(data.get("limit0", DEFAULT_LIMIT0))
            limit1 = int(data.get("limit1", DEFAULT_LIMIT1))
            lr = float(data.get("lr", DEFAULT_LR))
            fault_stage, fault_tick = _parse_fault(data)
        except (TypeError, ValueError):
            return jsonify({"error": "参数必须是数字"}), 400
        error = validate(mb, limit0, limit1)
        if error:
            return jsonify({"error": error}), 400
        if fault_stage is not None and fault_tick is None:
            return jsonify({"error": "注入故障时请填写故障拍号"}), 400
        try:
            result = run_pipeline(
                mb, limit0, limit1, lr=lr,
                fault_stage=fault_stage, fault_tick=fault_tick,
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(
            {
                "total_ticks": result["total_ticks"],
                "base_ticks": result["base_ticks"],
                "idle0": result["idle0"],
                "idle1": result["idle1"],
                "slot0_peak": result["slot0_peak"],
                "slot1_peak": result["slot1_peak"],
                "plan": result["plan"],
                "recovery_plan": result["recovery_plan"],
                "max_grad_diff": result["max_grad_diff"],
                "max_weight_diff": result["max_weight_diff"],
                "fault": result["fault"],
            }
        )

    @app.template_filter("f4")
    def format_f4(value):
        try:
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return value

    return app
