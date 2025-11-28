# app.py
from flask import Flask, request, send_file, jsonify
import pandas as pd
import numpy as np
import tempfile, os, io, base64, requests, datetime
import matplotlib.pyplot as plt
from lifetimes import BetaGeoFitter, GammaGammaFitter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

app = Flask(__name__)

def download_csv_from_url(url, dest_path):
    r = requests.get(url)
    r.raise_for_status()
    with open(dest_path, "wb") as f:
        f.write(r.content)

def compute_rfm(df):
    # normaliza nomes de coluna
    cols = [c.lower().strip() for c in df.columns]
    df.columns = cols
    if 'customer_id' not in df.columns or 'data_compra' not in df.columns:
        raise ValueError("CSV precisa conter pelo menos: customer_id, data_compra (e opcionalmente 'valor').")
    df['data_compra'] = pd.to_datetime(df['data_compra'])
    today = df['data_compra'].max() + pd.Timedelta(days=1)
    grouped = df.groupby('customer_id').agg({
        'data_compra': lambda x: (today - x.max()).days,
        'customer_id': 'count',
        'valor': 'sum' if 'valor' in df.columns else ('data_compra' if False else 0)
    }).reset_index()
    grouped.columns = ['customer_id', 'recencia', 'frequencia', 'monetario']
    # if monetario is 0 because not provided handle gracefully
    if grouped['monetario'].dtype == 'O':
        grouped['monetario'] = grouped['monetario'].astype(float)
    return grouped, today

def fit_bg_nbd_and_gg(rfm):
    # prepare lifetimes inputs: frequency = repeat purchases (count-1 usually),
    # but lifetimes commonly expects frequency = number of repeat transactions;
    # however we'll use as-is when frequency>=1
    # to be safe convert frequency to (frequencia - 1) but keep non-negative
    rfm['frequency_for_model'] = rfm['frequencia'].apply(lambda x: max(0, int(x)-1))
    # recency (in days) and T (age) approximate: here use recencia as recency and assume T = max recency
    # lifetimes expects recency and T in same units; a simple approximation:
    rfm['T'] = rfm['recencia']  # approximation - acceptable for demo
    bgf = BetaGeoFitter(penalizer_coef=0.0)
    bgf.fit(rfm['frequency_for_model'], rfm['recencia'], rfm['T'])
    rfm['p_alive_90'] = bgf.conditional_probability_alive(rfm['frequency_for_model'], rfm['recencia'], 90)
    rfm['p_churn_90'] = 1 - rfm['p_alive_90']

    # Gamma-Gamma for monetary value if possible
    ggf = None
    try:
        ggf = GammaGammaFitter(penalizer_coef=0.0)
        # GammaGamma expects non-zero positive monetary_value per transaction; we approximate avg monetary:
        # avoid zeros:
        rfm['avg_value'] = rfm.apply(lambda r: r['monetario']/r['frequencia'] if r['frequencia']>0 else 0, axis=1)
        # remove zeros rows for fitting
        nonzero = rfm[rfm['avg_value']>0]
        if len(nonzero) >= 5:
            ggf.fit(nonzero['frequency_for_model'], nonzero['avg_value'])
            rfm['ltv_6m'] = ggf.customer_lifetime_value(
                bgf,
                rfm['frequency_for_model'],
                rfm['recencia'],
                rfm['avg_value'],
                time=6,
                discount_rate=0.01
            )
        else:
            rfm['ltv_6m'] = 0.0
    except Exception as e:
        rfm['ltv_6m'] = 0.0

    return bgf, ggf, rfm

def generate_plots(rfm, out_dir):
    files = {}
    plt.figure(figsize=(6,4))
    rfm['recencia'].hist(bins=20)
    plt.title('Distribuição de Recência (dias)')
    p1 = os.path.join(out_dir,"recency.png")
    plt.savefig(p1, bbox_inches='tight'); plt.close()
    files['recency'] = p1

    plt.figure(figsize=(6,4))
    rfm['frequencia'].hist(bins=20)
    plt.title('Distribuição de Frequência')
    p2 = os.path.join(out_dir,"frequency.png")
    plt.savefig(p2, bbox_inches='tight'); plt.close()
    files['frequency'] = p2

    # top churn risk
    plt.figure(figsize=(8,4))
    top = rfm.sort_values('p_churn_90', ascending=False).head(10)
    plt.barh(top['customer_id'].astype(str), top['p_churn_90'])
    plt.title('Top 10 clientes por probabilidade de churn (90d)')
    p3 = os.path.join(out_dir,"top_churn.png")
    plt.savefig(p3, bbox_inches='tight'); plt.close()
    files['top_churn'] = p3

    return files

def make_pdf(empresa, rfm, plots, out_path):
    c = canvas.Canvas(out_path, pagesize=A4)
    width, height = A4
    margin = 40
    y = height - margin

    c.setFont("Helvetica-Bold", 18)
    c.drawString(margin, y, f"Análise de Churn — {empresa}")
    y -= 30

    c.setFont("Helvetica", 11)
    summary = f"Clientes analisados: {len(rfm)}  |  Média churn(90d): {rfm['p_churn_90'].mean():.2%}"
    c.drawString(margin, y, summary)
    y -= 30

    # draw plots
    for key in ['recency','frequency','top_churn']:
        if key in plots:
            img = ImageReader(plots[key])
            iw, ih = img.getSize()
            factor = 400.0/iw
            img_w = iw * factor
            img_h = ih * factor
            if y - img_h < margin:
                c.showPage()
                y = height - margin
            c.drawImage(plots[key], margin, y-img_h, width=img_w, height=img_h)
            y -= img_h + 20

    # add table top 10 risk
    if y < 200:
        c.showPage()
        y = height - margin

    c.setFont("Helvetica-Bold", 12)
    c.drawString(margin, y, "Top 10 - Risco de Churn (90 dias)")
    y -= 20
    c.setFont("Helvetica", 9)
    top10 = rfm.sort_values('p_churn_90', ascending=False).head(10)
    # table header
    c.drawString(margin, y, "customer_id")
    c.drawString(margin+120, y, "freq")
    c.drawString(margin+180, y, "recency")
    c.drawString(margin+260, y, "churn_90")
    c.drawString(margin+340, y, "ltv_6m")
    y -= 14
    for _, row in top10.iterrows():
        c.drawString(margin, y, str(row['customer_id']))
        c.drawString(margin+120, y, str(int(row['frequencia'])))
        c.drawString(margin+180, y, str(int(row['recencia'])))
        c.drawString(margin+260, y, f"{row['p_churn_90']:.2%}")
        c.drawString(margin+340, y, f"{row.get('ltv_6m',0):.2f}")
        y -= 12
        if y < margin + 60:
            c.showPage()
            y = height - margin
    c.save()

@app.route("/churn", methods=["POST"])
def churn_endpoint():
    try:
        payload = request.get_json(force=True)
        # Accept either a public URL to CSV in "file_url" OR inline CSV base64 in "file_base64"
        file_url = payload.get("file_url")
        file_base64 = payload.get("file_base64")
        empresa = payload.get("empresa", "Cliente")

        tmpdir = tempfile.mkdtemp(prefix="churn_")
        csv_path = os.path.join(tmpdir,"input.csv")

        if file_url:
            download_csv_from_url(file_url, csv_path)
        elif file_base64:
            b = base64.b64decode(file_base64)
            with open(csv_path, "wb") as f:
                f.write(b)
        else:
            return jsonify({"status":"error","message":"Envie 'file_url' or 'file_base64'"}), 400

        df = pd.read_csv(csv_path)
        rfm, today = compute_rfm(df)
        bgf, ggf, rfm = fit_bg_nbd_and_gg(rfm)
        plots = generate_plots(rfm, tmpdir)

        pdf_path = os.path.join(tmpdir, "report.pdf")
        make_pdf(empresa, rfm, plots, pdf_path)

        return send_file(pdf_path, download_name="churn_report.pdf", as_attachment=True)
    except Exception as e:
        return jsonify({"status":"error","message": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))