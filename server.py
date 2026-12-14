import csv
import io
from pathlib import Path

import anthropic
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import UnidentifiedImageError
from pydantic import BaseModel

from memo_to_csv import extract, normalize_rows  # .env の読み込みと HEIC 対応もここで行われる

BASE_DIR = Path(__file__).parent
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 1枚 20MB まで
ENCODINGS = {"utf-8-sig": "utf-8", "cp932": "shift_jis"}

app = FastAPI(title="メモ→CSV")
client = anthropic.Anthropic()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.post("/api/extract")
def api_extract(file: UploadFile = File(...), columns: str = Form("")) -> dict:
    """画像を1枚受け取り、表データ（列・行・注意点）を返す"""
    data = file.file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "画像が大きすぎます。20MB以下の画像を選んでください。")

    fixed = [c.strip() for c in columns.split(",") if c.strip()] or None
    try:
        # extract は Path を想定しているが、Pillow はメモリ上のデータも開けるのでそのまま渡す
        result = extract(client, io.BytesIO(data), fixed)
    except UnidentifiedImageError:
        raise HTTPException(400, "画像として開けませんでした。JPEG・PNG・HEIC の写真を選んでください。")
    except anthropic.APIError as e:
        raise HTTPException(502, f"読み取りサービスでエラーが起きました: {e}")
    except RuntimeError as e:
        raise HTTPException(502, str(e))

    cols = fixed or result.get("columns") or ["内容"]
    return {
        "columns": cols,
        "rows": normalize_rows(result, cols),
        "notes": result.get("notes", ""),
    }


class CsvRequest(BaseModel):
    columns: list[str]
    rows: list[list[str]]
    encoding: str = "utf-8-sig"


@app.post("/api/csv")
def api_csv(req: CsvRequest) -> Response:
    """画面で修正した表を CSV に変換して返す（Shift_JIS にも対応するためサーバーで作る）"""
    if req.encoding not in ENCODINGS:
        raise HTTPException(400, "文字コードは utf-8-sig か cp932 を指定してください。")
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(req.columns)
    writer.writerows(req.rows)
    body = buf.getvalue().encode(req.encoding, errors="replace")
    return Response(body, media_type=f"text/csv; charset={ENCODINGS[req.encoding]}")