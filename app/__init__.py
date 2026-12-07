"""Flask 试跑页：设置微批大小与两段激活槽位上限，求最短拍计划并实际运行。"""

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

        if request.method == "POST":
            try:
                mb = _parse_int(request.form, "micro_batch_size", DEFAULT_MB)
                limit0 = _parse_int(request.form, "limit0", DEFAULT_LIMIT0)
                limit1 = _parse_int(request.form, "limit1", DEFAULT_LIMIT1)
                lr = float(request.form.get("lr", str(DEFAULT_LR)).strip() or DEFAULT_LR)
            except ValueError:
                error = "请输入合法的数字参数"
            else:
                error = validate(mb, limit0, limit1)
                if error is None:
                    result = run_pipeline(mb, limit0, limit1, lr=lr)
        else:
            # 首次进入直接给一组默认试跑结果
            result = run_pipeline(DEFAULT_MB, DEFAULT_LIMIT0, DEFAULT_LIMIT1, lr=DEFAULT_LR)

        return render_template(
            "index.html",
            error=error,
            result=result,
            samples_x=X.tolist(),
            samples_y=y.flatten().tolist(),
            form_values={"micro_batch_size": mb, "limit0": limit0, "limit1": limit1, "lr": lr},
        )

    @app.route("/api/run", methods=["POST"])
    def api_run():
        data = request.get_json(silent=True) or {}
        try:
            mb = int(data.get("micro_batch_size", DEFAULT_MB))
            limit0 = int(data.get("limit0", DEFAULT_LIMIT0))
            limit1 = int(data.get("limit1", DEFAULT_LIMIT1))
            lr = float(data.get("lr", DEFAULT_LR))
        except (TypeError, ValueError):
            return jsonify({"error": "参数必须是数字"}), 400
        error = validate(mb, limit0, limit1)
        if error:
            return jsonify({"error": error}), 400
        result = run_pipeline(mb, limit0, limit1, lr=lr)
        return jsonify(
            {
                "total_ticks": result["total_ticks"],
                "idle0": result["idle0"],
                "idle1": result["idle1"],
                "slot0_peak": result["slot0_peak"],
                "slot1_peak": result["slot1_peak"],
                "plan": result["plan"],
                "max_grad_diff": result["max_grad_diff"],
                "max_weight_diff": result["max_weight_diff"],
            }
        )

    @app.template_filter("f4")
    def format_f4(value):
        try:
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return value

    return app
