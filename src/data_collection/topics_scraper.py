import pandas as pd
from bs4 import BeautifulSoup
import requests
import time
from src.utils.helpers import has_at_least_n_replies

def scrape_topics(max_topics=100, out_path=r"data/topics.csv", min_replies=0):
    """Collect thread rows from the Help with Scripts subforum.

    min_replies=0 by default. The earlier hard-coded threshold of 5 conditioned
    the sample on reply count, which is a dependent variable in RQ1 ("how do
    problem types differ in number of replies") and RQ2 — it truncated the
    distribution and removed every unanswered thread, i.e. exactly the
    questions whose problem types matter most. Keep it at 0 unless a specific
    analysis needs discussion-bearing threads only.
    """
    headers = {
        "User-Agent": "SO4K student research project"
    }

    clean_rows = []
    seen_links = set()
    page_number = 1
    id=0

    while len(clean_rows)<max_topics:
        url = f"https://scratch.mit.edu/discuss/7/?page={page_number}"

        print("table_lenght:", len(clean_rows))
        print("Scraping:", url)

        page = requests.get(url, headers=headers, timeout=10)

        soup = BeautifulSoup(page.text, "lxml")

        table = soup.find("tbody")
        if page_number == 1:
            rows = [row for row in table.find_all('tr')[7:]
                    if has_at_least_n_replies(row, min_replies)]
        else:
            rows = [row for row in table.find_all('tr')
                    if has_at_least_n_replies(row, min_replies)]

        for row in rows:
            title_cell = row.find("td", class_="tcl")
            link=row.find('a')["href"]
            # a thread bumped by a new reply can re-appear on a later page; skip dups
            if link in seen_links:
                continue
            seen_links.add(link)
            replies_cell = row.find("td", class_="tc2")
            views_cell = row.find("td", class_="tc3")
            last_post_cell = row.find("td", class_="tcr")
            topic_user = title_cell.get_text(" ", strip=True).split(" by ")
            last_post = last_post_cell.get_text(" ", strip=True).split(" by ")

            clean_row = {
                "topic_id": id,
                "title": topic_user[0].strip(),
                "link": link,
                "poster": topic_user[1].strip() if len(topic_user) > 1 else None,
                "replies": int(replies_cell.get_text(strip=True)),
                "views": int(views_cell.get_text(strip=True)),
                "last_post_date": last_post[0].strip(),
                "last_user": last_post[1].strip() if len(last_post) > 1 else None,
            }
            if len(clean_rows)>=max_topics:
                break
            clean_rows.append(clean_row)
            id+= 1
        page_number += 1
        time.sleep(1.5)

    df = pd.DataFrame(clean_rows)
    df.to_csv(out_path, index=False)
    return df