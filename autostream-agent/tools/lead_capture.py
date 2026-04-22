"""
tools/lead_capture.py
Mock Lead Capture Tool for AutoStream Agent
"""

import json
import re
from datetime import datetime


def mock_lead_capture(name: str, email: str, platform: str) -> dict:
    """
    Mock API function to capture a qualified lead.
    
    Args:
        name     : Full name of the lead
        email    : Email address of the lead
        platform : Creator platform (YouTube, Instagram, TikTok, etc.)
    
    Returns:
        dict with status and lead_id
    """
    print("\n" + "=" * 50)
    print("🎯  LEAD CAPTURED SUCCESSFULLY")
    print("=" * 50)
    print(f"  Name     : {name}")
    print(f"  Email    : {email}")
    print(f"  Platform : {platform}")
    print(f"  Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50 + "\n")

    # Simulate a lead ID that would be returned by a real CRM
    lead_id = f"LEAD-{abs(hash(email)) % 100000:05d}"

    return {
        "status": "success",
        "lead_id": lead_id,
        "message": f"Lead captured successfully: {name}, {email}, {platform}",
        "timestamp": datetime.now().isoformat(),
    }


def validate_email(email: str) -> bool:
    """Simple email format validation."""
    pattern = r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$"
    return bool(re.match(pattern, email))


def validate_platform(platform: str) -> bool:
    """Check that the platform is one of the known content platforms."""
    known_platforms = [
        "youtube", "instagram", "tiktok", "twitter", "x",
        "facebook", "twitch", "linkedin", "snapchat", "other"
    ]
    return platform.strip().lower() in known_platforms


SUPPORTED_PLATFORMS = [
    "YouTube", "Instagram", "TikTok", "Twitter/X",
    "Facebook", "Twitch", "LinkedIn", "Snapchat", "Other"
]
