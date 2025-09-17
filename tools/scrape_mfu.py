import os, re, requests
from bs4 import BeautifulSoup

OUT = "data/_scraped"
os.makedirs(OUT, exist_ok=True)

PAGES = {
    "home": "https://mfu.ac.th/home.html",
    "about_biography": "https://mfu.ac.th/about-mfu/introduction-mfu/biography.html",
    # เติมลิงก์อื่นๆ ที่อยากดึง
}

def clean_text(t):
    t = re.sub(r"\r", "", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

def extract_main(html):
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script","style","noscript"]): tag.extract()
    text = soup.get_text("\n")
    # เก็บบรรทัดที่มีสาระ
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 4]
    return clean_text("\n".join(lines))

def fetch(url): 
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    return r.text

def dump_md(name, url, text):
    path = os.path.join(OUT, f"{name}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Source: {url}\n\n{text}\n")
    print("Wrote:", path)

if __name__ == "__main__":
    for name, url in PAGES.items():
        html = fetch(url)
        text = extract_main(html)
        dump_md(name, url, text)
