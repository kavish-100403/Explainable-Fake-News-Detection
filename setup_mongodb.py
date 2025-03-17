# MongoDB setup script for populating sample data

import pymongo
from datetime import datetime


def setup_mongodb():
    """
    Set up MongoDB connection and create indexes if needed
    """
    try:
        # Connect to MongoDB
        client = pymongo.MongoClient("mongodb://localhost:27017/")

        # Create or access the database
        db = client["fake_news_db"]

        # Check if collection exists, create it if not
        if "news_data" not in db.list_collection_names():
            # Create the collection
            db.create_collection("news_data")
            print("Collection 'news_data' created successfully.")

        # Create text index for better search performance
        db["news_data"].create_index([("article_text", pymongo.TEXT)])
        print("Text index created on article_text field.")

        return db
    except Exception as e:
        print(f"Error setting up MongoDB: {e}")
        return None


def add_sample_articles(db):
    """
    Add sample articles to the MongoDB collection
    """
    if db is None:  # Changed from 'if not db:'
        print("Database connection failed.")
        return

    collection = db["news_data"]

    # Sample articles
    sample_articles = [
        {
            "article_text": "WASHINGTON (Reuters) - The head of a conservative Republican faction in the U.S. Congress, who voted this month for a huge expansion of the national debt to pay for tax cuts, called himself a 'fiscal conservative' on Sunday and urged budget restraint in 2018.",
            "source_url": "https://www.reuters.com/article/us-usa-congress-budget/republican-fiscal-hawks-raise-a-warning-flag-over-spending-idUSKBN1EQ0CD",
            "publication_date": datetime(2017, 12, 31),
            "is_fake": False,
            "added_date": datetime.now(),
        },
        # Add more sample articles as needed
    ]

    # Insert sample articles if they don't already exist
    for article in sample_articles:
        # Check if article already exists (by source_url)
        existing = collection.find_one({"source_url": article["source_url"]})
        if not existing:
            collection.insert_one(article)
            print(f"Added article from {article['source_url']}")
        else:
            print(f"Article from {article['source_url']} already exists")


# Run the setup
if __name__ == "__main__":
    print("Setting up MongoDB for fake news detection...")
    db = setup_mongodb()
    if db is not None:  # Changed from 'if db:'
        add_sample_articles(db)
        print("Setup complete!")
    else:
        print("Setup failed.")
