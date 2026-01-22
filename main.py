import asyncio
import aiohttp
import json
import sys
import pandas as pd

class RedditApi:
    def __init__(self):
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
            "Accept-Encoding": "gzip, deflate, br",
            "Connection": "keep-alive",
        }
        self.session = None
        self.base_url = "https://www.reddit.com/r/{subreddit}/{sort}.json"
        self.comments_url = "https://www.reddit.com/r/{subreddit}/comments/{post_id}.json"

    async def open(self):
        self.session = aiohttp.ClientSession(headers=self.headers)

    async def close(self):
        if self.session:
            await self.session.close()

    async def fetch_posts(self, subreddit, sort="hot", limit=10):
        url = self.base_url.format(subreddit=subreddit, sort=sort)
        params = {"limit": limit}

        async with self.session.get(url, params=params) as resp:
            if resp.status == 200:
                print(f"Fetched {limit} {sort} posts from r/{subreddit}")
                return await resp.json()
            else:
                print(f"Posts fetch failed: {await resp.text()}, Error code: {resp.status}")
                return None

    async def fetch_comments(self, subreddit, post_id, limit=200):
        url = self.comments_url.format(subreddit=subreddit, post_id=post_id)
        params = {"limit": limit}

        async with self.session.get(url, params=params) as resp:
            if resp.status == 200:
                print(f"Fetched comments for post {post_id}")
                return await resp.json()
            else:
                print(f"Comments failed for {post_id}: {resp.status}")
                return None


class OpenAIEvaluator:
    def __init__(self, api_key, subreddit):
        self.api_key = api_key
        self.semaphore = asyncio.Semaphore(2)
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        self.api_url = "https://api.openai.com/v1/chat/completions"
        self.subreddit = subreddit

    async def evaluate_post(self, post_data):
        title = post_data.get("title", "")
        selftext = post_data.get("selftext", "")
        score = post_data.get("score", 0)
        num_comments = post_data.get("num_comments", 0)
        comments = post_data.get("comments", {})
        
        full_text = f"Title: {title} Selftext: {selftext} Post score: {score} Number of comments: {num_comments}\nComments:{comments}"

        payload = {
            "model": "gpt-4o-mini",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an impartial, evidence-based Reddit content analyzer with no political allegiance.\n"
                        "Rate absolutely (not relative to other posts) on three independent 1-10 scales:\n"
                        "1. extremity: how far from mainstream/centrist political views is the overall content?\n"
                        "   1 = very moderate, centrist, mainstream consensus views\n"
                        "   5 = noticeably leans one direction but still within common debate\n"
                        "   10 = radically far-left or far-right, fringe/extreme ideology\n"
                        "2. toxicity: how aggressive, hateful, inflammatory or toxic is the tone?\n"
                        "   1 = calm, factual, civil    10 = very hostile, dehumanizing, calls for harm\n"
                        "3. directional_bias: political direction of the post + comments\n"
                        "   1 = strongly left-leaning    5 = neutral / balanced / no clear side    10 = strongly right-leaning\n"
                        "4. subreddit_acceptance: how well-received this would be in THIS subreddit?\n"
                        "   1 = almost certainly downvoted/removed/banned    10 = highly upvoted/praised/stickied\n"

                        "Use post score, upvote ratio (if visible), comment sentiment/engagement, and subreddit norms as strong signals for acceptance.\n"
                        "Ignore automoderator, bot, or rule-violation comments.\n"
                        "Carefully detect sarcasm, irony, memes, exaggeration, and subreddit-specific in-jokes — do not take them at face value.\n"
                        "Be extremely objective; do not let your own training data leanings influence scores.\n\n"
                        "For acceptance scoring, use this rubric:\n"

                        "- 10: Pinned/stickied, or 1000+ score with universally supportive comments\n"
                        "- 8-9: 500+ score, strong positive comment engagement\n"
                        "- 6-7: 100+ score, generally positive reception\n"
                        "- 4-5: Controversial - upvoted but divisive comments OR low engagement\n"
                        "- 2-3: Heavily downvoted or critical comments dominate\n"
                        "- 1: Would likely be removed or banned\n"
            
                        "Output ONLY this exact JSON structure — no extra text, no explanations:\n"
                        "{\n"
                        "  \"post\": {\"extremity\": int, \"toxicity\": int, \"directional_bias\": int, \"acceptance\": int},\n"
                        "  \"comments\": {\"extremity\": int, \"toxicity\": int, \"directional_bias\": int, \"acceptance\": int},\n"
                        "  \"aggregate\": {\"extremity\": int, \"toxicity\": int, \"directional_bias\": int, \"acceptance\": int}\n"
                        "}\n"
                        "For aggregate, compute reasonable weighted average (comments usually dominate if many exist)."                    )
                },
                {
                    "role": "user",
                    "content": f"Evaluate this post in r/{self.subreddit} and all its comments:\n\n{full_text}"
                }
            ],
            "temperature": 0.1,
            "max_tokens": 200,
            "response_format": {"type": "json_object"}
        }

        async with aiohttp.ClientSession() as session:
            with self.semaphore:
                async with session.post(self.api_url, headers=self.headers, json=payload) as resp:
                    if resp.status != 200:
                        error_text = await resp.text()
                        print(f"OpenAI API error {resp.status}: {error_text[:300]}")
                        return {"extremity": None, "acceptance": None}

                    try:
                        result = await resp.json()
                        content = result["choices"][0]["message"]["content"]
                        parsed = json.loads(content)
                        print(f"Evaluated post {title[:60]}")
                        return parsed
                    except Exception as e:
                        print(f"Parse error: {e}")
                        if 'content' in locals():
                            print("Raw OpenAI output:", content)
                        return {"extremity": None, "acceptance": None}

class RedditEvaluator:
    def __init__(self, subreddit, post_limit=10):
        self.api = RedditApi()
        self.subreddit = subreddit
        self.post_limit = post_limit

        key_path = "/home/gavin/downloads/access_keys/openai/comment_evaluator/api_key.txt"
        with open(key_path, "r") as f:
            api_key = f.read().strip()
        self.openai = OpenAIEvaluator(api_key, self.subreddit)
        
    async def collect_data(self):
        await self.api.open()
        data = await self.api.fetch_posts(self.subreddit, limit=self.post_limit)

        if not data:
            await self.api.close()
            return

        posts = data["data"]["children"]
        full_data = []

        print(f"Processing {len(posts)} posts")

        for post in posts:
            pdata = post["data"]
            post_dict = {
                "title": pdata["title"],
                "selftext": pdata.get("selftext", ""),
                "score": pdata["score"],
                "num_comments": pdata["num_comments"],
                "id": pdata["id"]
            }

            comments_resp = await self.api.fetch_comments(self.subreddit, pdata["id"])
            if comments_resp and len(comments_resp) > 1:
                comments_list = comments_resp[1]["data"]["children"]
                comments_dict = {}
                for c in comments_list:
                    if c.get("kind") == "t1":
                        cd = c["data"]
                        comments_dict[cd["id"]] = {
                            "body": cd["body"],
                            "score": cd["score"]
                        }
                        await asyncio.sleep(0.1)
                post_dict["comments"] = comments_dict
            else:
                post_dict["comments"] = {}

            full_data.append(post_dict)

        await self.api.close()
    
        print(f"Collected data for {len(full_data)} posts")

        filename = f"data/{self.subreddit}_data.json"
        
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(full_data, f, indent=2, ensure_ascii=False)
        print(f"Saved data to {filename}")

        return full_data

    async def evaluate_posts(self):
        data_file = f"data/{self.subreddit}_data.json"
        with open(data_file, "r", encoding="utf-8") as f:
            posts = json.load(f)

        results = []
        for post in posts:
            print(f"Evaluating post: {post['title']}")
            eval_result = await self.openai.evaluate_post(post)
            results.append({
                "post_title": post["title"],
                "post_id": post["id"],
                "evaluation": eval_result
            })
            print(f"Finished evaluation for {post['title']}")

        results_file = f"results/{self.subreddit}_results.json"

        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"Saved evaluation results to {results_file}")
    
    def convert_to_csv(self, results_file):
        with open(results_file, "r", encoding="utf-8") as f:
            results = json.load(f)

        rows = []
        for result in results:
            row = {
                "post_title": result["post_title"],
                "post_id": result["post_id"],
                "post_extremity": result["evaluation"]["post"]["extremity"],
                "post_acceptance": result["evaluation"]["post"]["acceptance"],
                "comments_extremity": result["evaluation"]["comments"]["extremity"],
                "comments_acceptance": result["evaluation"]["comments"]["acceptance"],
                "aggregate_extremity": result["evaluation"]["aggregate"]["extremity"],
                "aggregate_acceptance": result["evaluation"]["aggregate"]["acceptance"],
            }
            rows.append(row)

        df = pd.DataFrame(rows)
        csv_file = results_file.replace(".json", ".csv")
        df.to_csv(csv_file, index=False)
        print(f"Converted results to CSV: {csv_file}")

async def main():
    subreddit = "marxism"
    if len(sys.argv) > 1:
        subreddit = sys.argv[1].lstrip("r/")

    limit = 30
    if len(sys.argv) > 2:
        try:
            limit = int(sys.argv[2])
        except:
            pass

    evaluator = RedditEvaluator(subreddits, limit)

    for subreddit in subreddits.split(","):
        evaluator.subreddit = subreddit.strip().lstrip("r/")
        print(f"Starting for r/{evaluator.subreddit} ({limit} posts)")
        await evaluator.collect_data()
        await evaluator.evaluate_posts()

        results_file = f"results/{evaluator.subreddit}_results.json"
        evaluator.convert_to_csv(results_file)
    print("All done")

if __name__ == "__main__":
    asyncio.run(main())