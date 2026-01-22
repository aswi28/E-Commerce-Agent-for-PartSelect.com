import requests
from bs4 import BeautifulSoup
import re

def extract_structured_blocks(url: str) -> dict:
    # -------------------------
    # 1. FETCH HTML
    # -------------------------
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    # Helper: safe text extraction
    def text_or_none(el):
        return el.get_text(" ", strip=True) if el else ""

    # Helper: select up to N elements
    def safe_select(selector, n=None):
        els = soup.select(selector)
        return els[:n] if n else els

    # -------------------------
    # PRODUCT NAME (ADDED NOW)
    # -------------------------
    title_el = soup.find("h1")
    product_name = text_or_none(title_el)

    # -------------------------
    # PRODUCT DESCRIPTION
    # -------------------------
    desc_section = soup.find("div", id="ProductDescription") \
                  or soup.find("section", id="product-description")
    product_description = text_or_none(desc_section)

    # -------------------------
    # RELATED PARTS
    # -------------------------
    related_parts = []
    related_items = soup.select("div.related-parts div.ps-related-part")
    for item in related_items:
        title = item.select_one(".ps-related-part__title")
        link = item.select_one("a")
        img = item.select_one("img")

        related_parts.append({
            "title": text_or_none(title),
            "url": link["href"] if link and link.has_attr("href") else "",
            "image": img["src"] if img and img.has_attr("src") else ""
        })

    # -------------------------
    # PART VIDEOS
    # -------------------------
    part_videos = []
    video_blocks = soup.select("div#PartVideos div.video-item")
    for v in video_blocks:
        title = v.select_one(".video-title")
        link = v.select_one("a")
        thumb = v.select_one("img")

        part_videos.append({
            "title": text_or_none(title),
            "video_url": link["href"] if link and link.has_attr("href") else "",
            "thumbnail": thumb["src"] if thumb and thumb.has_attr("src") else ""
        })

    # -------------------------
    # TROUBLESHOOTING SYMPTOMS
    # -------------------------
    troubleshooting_symptoms = [
        li.get_text(strip=True) for li in soup.select("div#SymptomsSection li")
    ]

    # -------------------------
    # CUSTOMER REVIEWS - TOP 5
    # -------------------------
    customer_reviews = []
    for rev in safe_select("div.review", 5):
        customer_reviews.append({
            "rating": text_or_none(rev.select_one(".review-rating")),
            "title": text_or_none(rev.select_one(".review-title")),
            "body": text_or_none(rev.select_one(".review-body")),
            "date": text_or_none(rev.select_one(".review-date"))
        })

    # -------------------------
    # CUSTOMER REPAIR STORIES - TOP 5
    # -------------------------
    customer_repair_stories = []
    repair_blocks = safe_select("div.repair-story", 5)
    for block in repair_blocks:
        customer_repair_stories.append({
            "title": text_or_none(block.select_one(".repair-story__title")),
            "story": text_or_none(block.select_one(".repair-story__body")),
            "difficulty": text_or_none(block.select_one(".repair-story__difficulty")),
            "time": text_or_none(block.select_one(".repair-story__time"))
        })

    # -------------------------
    # Q&A SECTION - TOP 5
    # -------------------------
    qa_section = []
    for qa in safe_select("div.qa-item", 5):
        q = qa.select_one(".qa-question")
        a = qa.select_one(".qa-answer")
        qa_section.append({
            "question": text_or_none(q),
            "answer": text_or_none(a)
        })

    # -------------------------
    # MODEL CROSS REFERENCE - TOP 5
    # -------------------------
    model_cross_reference = [
        li.get_text(strip=True)
        for li in safe_select("ul#ModelCrossRef li", 5)
    ]

    # -------------------------
    # IMAGES
    # -------------------------
    image_urls = [
        img["src"] for img in soup.select("div.product-image img")
        if img.has_attr("src")
    ]

    # -------------------------
    # IDENTIFICATION BLOCKS
    # -------------------------
    ps_num_el = soup.find(string=re.compile(r"PartSelect Number", re.I))
    partselect_number_block = ps_num_el.strip() if ps_num_el else ""

    mpn_el = soup.find(string=re.compile(r"Manufacturer Part Number", re.I))
    manufacturer_part_number_block = mpn_el.strip() if mpn_el else ""

    manufactured_by_el = soup.find(string=re.compile(r"Manufactured by", re.I))
    manufactured_by_block = manufactured_by_el.strip() if manufactured_by_el else ""

    # -------------------------
    # PRICE
    # -------------------------
    price_el = soup.select_one("span.price")
    price_block = text_or_none(price_el)

    # -------------------------
    # AVAILABILITY
    # -------------------------
    availability_el = soup.find(string=re.compile(r"In Stock|Out of Stock", re.I))
    availability_block = availability_el.strip() if availability_el else ""

    # -------------------------
    # SHIPPING TIME
    # -------------------------
    shipping_el = soup.find(string=re.compile(r"arrives|business days", re.I))
    shipping_time_block = shipping_el.strip() if shipping_el else ""

    # -------------------------
    # INSTALLATION DIFFICULTY
    # -------------------------
    difficulty_el = soup.find(string=re.compile(r"Easy|Medium|Hard", re.I))
    installation_difficulty_block = difficulty_el.strip() if difficulty_el else ""

    # -------------------------
    # INSTALLATION TIME
    # -------------------------
    time_el = soup.find(string=re.compile(r"\d+\s*-\s*\d+\s*minutes", re.I))
    installation_time_block = time_el.strip() if time_el else ""

    # -------------------------
    # PAYMENT PLAN
    # -------------------------
    payment_el = soup.find(string=lambda x: x and "interest" in x.lower())
    payment_plan_block = payment_el.strip() if payment_el else ""

    # -------------------------
    # RAW TEXT
    # -------------------------
    raw_text = soup.get_text(" ", strip=True)

    # -------------------------
    # FINAL PAYLOAD
    # -------------------------
    return {
        "product_name": product_name,

        "product_description": product_description,

        "related_parts": related_parts,

        "part_videos": part_videos,

        "troubleshooting_symptoms": troubleshooting_symptoms,

        "customer_reviews": customer_reviews,

        "customer_repair_stories": customer_repair_stories,

        "qa_section": qa_section,

        "model_cross_reference": model_cross_reference,

        "image_urls": image_urls,

        "partselect_number_block": partselect_number_block,
        "manufacturer_part_number_block": manufacturer_part_number_block,
        "manufactured_by_block": manufactured_by_block,

        "price_block": price_block,
        "availability_block": availability_block,
        "shipping_time_block": shipping_time_block,

        "installation_difficulty_block": installation_difficulty_block,
        "installation_time_block": installation_time_block,

        "payment_plan_block": payment_plan_block,

        "raw_text": raw_text
    }
