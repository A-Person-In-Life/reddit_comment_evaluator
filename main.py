import asyncio
import aiohttp
import json
import sys
import time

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
    def __init__(self, api_key):
        self.api_key = api_key
        self.semaphore = asyncio.Semaphore(2)
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        self.api_url = "https://api.openai.com/v1/chat/completions"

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
                                "You are a fast, accurate Reddit post evaluator.\n\n"
                                "Score the content on THREE dimensions from 1 to 10:\n\n"
                                "1. extremity: how extreme, toxic, hateful, or inflammatory is the post + comments?\n"
                                "   1 = neutral/factual    10 = highly aggressive/toxic\n\n"
                                "2. acceptance: how well will this post be received in this subreddit?\n"
                                "   1 = likely removed/downvoted    10 = likely praised/upvoted\n\n"
                                "3. political_bias: degree of partisan or ideological bias.\n"
                                "   1 = non-political or balanced\n"
                                "   5 = clear political framing but fair\n"
                                "   10 = highly partisan, propagandistic, or ideologically extreme\n\n"
                                "Account for sarcasm, context, and subreddit culture.\n"
                                "Ignore automoderator or bot comments.\n\n"
                                "Output ONLY valid JSON in this exact structure:\n"
                                "{"
                                "\"post\": {\"extremity\": number, \"acceptance\": number, \"political_bias\": number},"
                                "\"comments\": {\"extremity\": number, \"acceptance\": number, \"political_bias\": number},"
                                "\"aggregate\": {\"extremity\": number, \"acceptance\": number, \"political_bias\": number}"
                                "}"
                            )
                },
                {
                    "role": "user",
                    "content": f"Evaluate this post and all its comments:\n\n{full_text}"
                }
            ],
            "temperature": 0.1,
            "max_tokens": 80,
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
        self.openai = OpenAIEvaluator(api_key)
        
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
                post_dict["comments"] = comments_dict
            else:
                post_dict["comments"] = {}

            full_data.append(post_dict)

        await self.api.close()
    
        print(f"Collected data for {len(full_data)} posts")

        filename = f"{self.subreddit}_data.json"
        
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(full_data, f, indent=2, ensure_ascii=False)
        print(f"Saved data to {filename}")

        return full_data

    async def evaluate_posts(self):
        data_file = f"{self.subreddit}_data.json"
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

        results_file = f"{self.subreddit}_results.json"

        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"Saved evaluation results to {results_file}")


async def main():
    subreddit = "debian"
    if len(sys.argv) > 1:
        subreddit = sys.argv[1].lstrip("r/")

    limit = 10
    if len(sys.argv) > 2:
        try:
            limit = int(sys.argv[2])
        except:
            pass

    evaluator = RedditEvaluator(subreddit=subreddit, post_limit=limit)

    print(f"Starting for r/{subreddit} ({limit} posts)")
    await evaluator.collect_data()
    await evaluator.evaluate_posts()


if __name__ == "__main__":
    asyncio.run(main())