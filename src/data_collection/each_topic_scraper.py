import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.utils.helpers import extract_clean_post_text


def scrape_each_topic(topics_path=r"data/topics.csv", out_path=r"data/each_topic.csv"):
    headers = {
        "User-Agent": "SO4K student research project"
    }
    topics = pd.read_csv(topics_path)
    user_text = []

    for topic_id, link in zip(topics["topic_id"], topics["link"]):
        page_number = 1
        page_numbers = [1]

        post_order = 0

        while page_number <= max(page_numbers):
            url = f"https://scratch.mit.edu{link}?page={page_number}"
            print("Scraping:", url)

            page = requests.get(url, headers=headers, timeout=10)
            soup = BeautifulSoup(page.text, "lxml")

            pages = soup.find("div", class_="pagination")
            if pages is not None:
                for item in pages.get_text(" ").split():
                    if item.isdigit():
                        page_numbers.append(int(item))

            boxes = soup.find_all("div", class_="box-content")

            for box in boxes:
                username = box.find("a", class_="black username")
                post = extract_clean_post_text(
                    box.find("div", class_="post_body_html")
                )

                reply_to = box.find("p", class_="bb-quote-author")

                if reply_to is not None:
                    reply_to_name = reply_to.text.split(" ")[0]
                else:
                    reply_to_name = None

                if username is not None:
                    user_text.append({
                        "topic_id": topic_id,
                        "user": username.text,
                        "post": post,
                        "post_order": post_order,
                        "reply_to": reply_to_name
                    })

                post_order += 1

            page_number += 1
            time.sleep(1.5)

    
    posts_table = pd.DataFrame(user_text).sort_values(by=["topic_id", "post_order"])
    posts_table.to_csv(out_path, index=False)

    return posts_table
