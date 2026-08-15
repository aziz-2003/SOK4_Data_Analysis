import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.utils.helpers import has_at_least_n_replies


def scrape_topics(max_topics=10, out_path=r"data/topics.csv", min_replies=1):
    """Collect thread rows from the Help with Scripts subforum.

    The study's deliberate scope is min_replies=config.SCRAPE_MIN_REPLIES (5),
    and is this function's actual default: we analyse threads that actually
    produced a discussion, since RQ2 is about the support children give each
    other and a thread with no replies contains none.

    It is a real limitation and belongs in the write-up, not just here. Because
    the sample is conditioned on reply count, and reply count is also a
    dependent variable in RQ1 ("how do problem types differ in number of
    replies"), the reply distribution is truncated from below: per-topic means
    cannot drop under 5, and differences between topics are compressed. Threads
    nobody answered are absent entirely, so the corpus cannot say which problems
    get ignored, and the solved rates sit above the forum's true rate because
    unanswered threads would skew toward unsolved/unknown rather than solved.

    Pass min_replies=0 for an unfiltered sample if that question is ever taken up.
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
