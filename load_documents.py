import os
import requests
import time

output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "documents")
os.makedirs(output_dir, exist_ok=True)

def download_arxiv_papers(search_query="machine+learning", max_results=15):
    """
    Automates the collection of multi-column, structurally complex academic PDFs.
    """
    print(f"\n--- Sourcing {max_results} Academic Papers from arXiv ---")
    url = f"http://export.arxiv.org/api/query?search_query=all:{search_query}&max_results={max_results}"
    response = requests.get(url)
    
    import xml.etree.ElementTree as ET
    root = ET.fromstring(response.content)
    
    # Parse the XML feed to find PDF links
    count = 0
    for entry in root.findall("{http://www.w3.org/2005/Atom}entry"):
        title = entry.find("{http://www.w3.org/2005/Atom}title").text.strip().replace("\n", "").replace(" ", "_")[:30]
        id_url = entry.find("{http://www.w3.org/2005/Atom}id").text
        arxiv_id = id_url.split("/abs/")[-1].split("v")[0]
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        
        try:
            print(f"Downloading Paper: {title}...")
            pdf_data = requests.get(pdf_url, headers={"User-Agent": "MSRIBenchmarkBot/1.0"}).content
            with open(f"{output_dir}/arxiv_{arxiv_id}.pdf", "wb") as f:
                f.write(pdf_data)
            count += 1
            time.sleep(3) # Polite rate limiting for academic servers
        except Exception as e:
            print(f"Skipped {title}: {e}")
            
    print(f"Successfully automated {count} academic paper downloads.")

def download_sec_10k_filings(ticker_list=[
    "MSFT", "AAPL", "NVDA", "AMZN", "META", "GOOGL", "GOOG", "BRK.B", "LLY", "AVGO",
    "TSLA", "UNH", "V", "XOM", "JPM", "JNJ", "MA", "PG", "COST", "HD",
    "NFLX", "ABBV", "AMD", "CRM", "MRK", "WMT", "CVX", "DIS", "PEP", "ADBE",
    "KO", "CSCO", "ACN", "ORCL", "BAC", "QCOM", "TXN", "AMAT", "PM", "VZ",
    "CMG", "LOW", "GE", "INTU", "IBM", "UNP", "ISRG", "CAT", "AXP", "MCD",
    "SPGI", "HON", "TXN", "T", "BKNG", "NKE", "SYK", "PFE", "MS", "LMT",
    "GS", "BLK", "TJX", "NEE", "AMGN", "COP", "RTX", "CELG", "ETN", "MDLZ",
    "REGN", "VRTX", "CB", "MMC", "PLTR", "PANW", "BMY", "CI", "MU", "ADI",
    "LRCX", "GILD", "DE", "BA", "MCO", "WM", "SO", "EOG", "HCA", "APH",
    "SHW", "SLB", "ITW", "MO", "NXPI", "TT", "ANET", "BDX", "EMR", "CL"
]):
    """
    Automates the collection of massive, tabular financial documents from SEC EDGAR.
    Note: SEC requires a declarative User-Agent string header containing email.
    """
    print(f"\n--- Sourcing 10-K Filings from SEC EDGAR for {ticker_list} ---")
    # SEC EDGAR requires a User-Agent with a contact email; set SEC_USER_AGENT="Your Name you@example.com".
    headers = {"User-Agent": os.environ["SEC_USER_AGENT"]}

    def sec_get(url, **kwargs):
        """GET with status checking; raises on non-200 or empty body."""
        resp = requests.get(url, headers=headers, timeout=30, **kwargs)
        if resp.status_code != 200:
            raise ValueError(f"HTTP {resp.status_code} from {url}")
        if not resp.content:
            raise ValueError(f"Empty response from {url}")
        return resp

    # Load the full ticker→CIK map once
    print("Loading SEC ticker-to-CIK mapping...")
    tickers_data = sec_get("https://www.sec.gov/files/company_tickers.json").json()
    ticker_to_cik = {v["ticker"].upper(): str(v["cik_str"]).zfill(10) for v in tickers_data.values()}
    time.sleep(0.5)

    count = 0
    for ticker in ticker_list:
        try:
            cik = ticker_to_cik.get(ticker.upper())
            if not cik:
                print(f"  CIK not found for {ticker}, skipping.")
                continue

            # Fetch the company's recent filings
            submissions = sec_get(f"https://data.sec.gov/submissions/CIK{cik}.json").json()
            time.sleep(0.5)

            filings = submissions.get("filings", {}).get("recent", {})
            forms = filings.get("form", [])
            accessions = filings.get("accessionNumber", [])

            # Find the most recent 10-K
            ten_k_idx = next((i for i, f in enumerate(forms) if f == "10-K"), None)
            if ten_k_idx is None:
                print(f"  No 10-K found for {ticker}, skipping.")
                continue

            accession_dashes = accessions[ten_k_idx]
            accession_flat   = accession_dashes.replace("-", "")
            cik_int = int(cik)

            # Fetch the filing index to locate the PDF
            index_url = (
                f"https://www.sec.gov/Archives/edgar/data/{cik_int}"
                f"/{accession_flat}/{accession_dashes}-index.json"
            )
            index_data = sec_get(index_url).json()
            time.sleep(0.5)
            documents = index_data.get("documents", [])

            # Prefer the primary 10-K PDF; fall back to any PDF in the filing
            pdf_doc = next(
                (d for d in documents if d.get("type") == "10-K" and d.get("document", "").endswith(".pdf")),
                next((d for d in documents if d.get("document", "").endswith(".pdf")), None)
            )
            if not pdf_doc:
                print(f"  No PDF document found for {ticker} 10-K, skipping.")
                continue

            pdf_url = (
                f"https://www.sec.gov/Archives/edgar/data/{cik_int}"
                f"/{accession_flat}/{pdf_doc['document']}"
            )
            print(f"  Downloading 10-K for {ticker}...")
            pdf_data = sec_get(pdf_url, timeout=120).content
            out_path = os.path.join(output_dir, f"{ticker}_10K.pdf")
            with open(out_path, "wb") as f:
                f.write(pdf_data)
            count += 1
            print(f"  Saved → {out_path}")
            time.sleep(1)

        except Exception as e:
            print(f"  Error fetching SEC data for {ticker}: {e}")

    print(f"Successfully downloaded {count} 10-K filings.")

# Run your automated sourcing pipeline
if __name__ == "__main__":
    # This single call instantly populates a chunk of your 'heavy_dense_text' archetype
    download_arxiv_papers(search_query="Marketing+LLM", max_results=15)
    #download_sec_10k_filings()