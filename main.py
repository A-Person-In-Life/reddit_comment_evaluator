import praw
import time

class Api:
    def __init__(self, client_id, client_secret, user_agent):
        self.reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
            ratelimit_seconds=300
        )

    def fetch_posts(self, subreddit_name, limit):
        subreddit = self.reddit.subreddit(subreddit_name)
        posts = []
        
        for submission in subreddit.hot(limit=limit):
            posts.append(submission)
        
        limits = self.reddit.auth.limits
        print(f"Remaining requests: {limits['remaining']}, Resets at: {limits['reset_timestamp']}")
        
        return posts