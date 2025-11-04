"""
Google Reviews scraper using modern Selenium 4.x.

This module provides functionality to scrape Google Maps reviews
with proper error handling, retry logic, and modern Selenium API.
"""

import time
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

from loguru import logger
from selenium import webdriver
from selenium.common.exceptions import (
    NoSuchElementException,
    TimeoutException,
    WebDriverException,
)
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
from webdriver_manager.chrome import ChromeDriverManager

from store_sentiments.config import get_config


@dataclass
class Review:
    """Data class for a single review."""

    store_name: str
    store_url: str
    reviewer_name: str
    rating: float
    review_text: str
    review_date: str
    scraped_at: datetime
    helpful_count: Optional[int] = None


class GoogleReviewsScraper:
    """Scraper for Google Maps reviews using modern Selenium 4.x."""

    def __init__(self, headless: bool = True):
        """
        Initialize the scraper.

        Args:
            headless: Run browser in headless mode
        """
        self.config = get_config()
        self.headless = headless
        self.driver: Optional[webdriver.Chrome] = None

    def _setup_driver(self) -> webdriver.Chrome:
        """
        Set up Chrome WebDriver with modern Selenium 4.x syntax.

        Returns:
            Configured Chrome WebDriver
        """
        chrome_options = Options()

        if self.headless or self.config.scraping.headless_mode:
            chrome_options.add_argument("--headless=new")

        # Additional options for stability
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument("--disable-blink-features=AutomationControlled")
        chrome_options.add_argument(f"user-agent={self.config.scraping.user_agent}")
        chrome_options.add_argument("--window-size=1920,1080")
        chrome_options.add_experimental_option("excludeSwitches", ["enable-logging"])

        # Use webdriver-manager to automatically handle driver installation
        service = Service(ChromeDriverManager().install())

        driver = webdriver.Chrome(service=service, options=chrome_options)
        driver.implicitly_wait(self.config.scraping.implicit_wait)

        logger.info("Chrome WebDriver initialized successfully")
        return driver

    def start(self) -> None:
        """Start the WebDriver."""
        if self.driver is None:
            self.driver = self._setup_driver()

    def stop(self) -> None:
        """Stop and quit the WebDriver."""
        if self.driver:
            self.driver.quit()
            self.driver = None
            logger.info("Chrome WebDriver closed")

    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()

    def _retry_on_failure(self, func, max_retries: Optional[int] = None):
        """
        Retry a function on failure.

        Args:
            func: Function to retry
            max_retries: Maximum number of retries

        Returns:
            Function result

        Raises:
            Exception from the last failed attempt
        """
        if max_retries is None:
            max_retries = self.config.scraping.retry_attempts

        last_exception = None
        for attempt in range(max_retries):
            try:
                return func()
            except Exception as e:
                last_exception = e
                if attempt < max_retries - 1:
                    wait_time = self.config.scraping.retry_delay * (2**attempt)
                    logger.warning(
                        f"Attempt {attempt + 1} failed: {e}. "
                        f"Retrying in {wait_time}s..."
                    )
                    time.sleep(wait_time)
                else:
                    logger.error(f"All {max_retries} attempts failed")

        raise last_exception

    def navigate_to_reviews(self, url: str) -> bool:
        """
        Navigate to a Google Maps URL and open the reviews section.

        Args:
            url: Google Maps URL

        Returns:
            True if successful, False otherwise
        """
        try:
            if not self.driver:
                raise RuntimeError("WebDriver not started. Call start() first.")

            logger.info(f"Navigating to {url}")
            self.driver.get(url)

            # Wait for page to load
            WebDriverWait(self.driver, self.config.scraping.page_load_timeout).until(
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )

            # Click on reviews tab if present
            try:
                reviews_button = WebDriverWait(self.driver, 10).until(
                    EC.element_to_be_clickable(
                        (By.XPATH, "//button[contains(@aria-label, 'Reviews')]")
                    )
                )
                reviews_button.click()
                time.sleep(2)  # Wait for reviews to load
                logger.info("Opened reviews section")
            except TimeoutException:
                logger.warning("Reviews button not found, assuming already on reviews")

            return True

        except Exception as e:
            logger.error(f"Error navigating to reviews: {e}")
            return False

    def scroll_reviews(self, max_scrolls: int = 10) -> None:
        """
        Scroll the reviews section to load more reviews.

        Args:
            max_scrolls: Maximum number of scroll attempts
        """
        try:
            # Find the scrollable reviews container
            scrollable_div = self.driver.find_element(
                By.XPATH,
                "//div[contains(@class, 'review') or contains(@role, 'feed')]"
            )

            last_height = self.driver.execute_script(
                "return arguments[0].scrollHeight", scrollable_div
            )

            for scroll_num in range(max_scrolls):
                # Scroll down
                self.driver.execute_script(
                    "arguments[0].scrollTo(0, arguments[0].scrollHeight);",
                    scrollable_div
                )
                time.sleep(2)  # Wait for content to load

                # Calculate new scroll height
                new_height = self.driver.execute_script(
                    "return arguments[0].scrollHeight", scrollable_div
                )

                # Break if no more content
                if new_height == last_height:
                    logger.info(f"Reached end of reviews after {scroll_num + 1} scrolls")
                    break

                last_height = new_height

        except NoSuchElementException:
            logger.warning("Scrollable element not found")
        except Exception as e:
            logger.error(f"Error scrolling reviews: {e}")

    def expand_all_reviews(self) -> None:
        """Expand all 'More' buttons to show full review text."""
        try:
            # Modern Selenium 4.x syntax for finding elements
            more_buttons = self.driver.find_elements(
                By.XPATH,
                "//button[contains(@aria-label, 'More') or contains(text(), 'More')]"
            )

            logger.info(f"Found {len(more_buttons)} 'More' buttons to expand")

            for button in more_buttons:
                try:
                    button.click()
                    time.sleep(0.3)  # Small delay between clicks
                except Exception as e:
                    # Button might not be clickable or already expanded
                    continue

        except Exception as e:
            logger.error(f"Error expanding reviews: {e}")

    def scrape_reviews(
        self,
        url: str,
        store_name: str,
        max_reviews: Optional[int] = None,
    ) -> List[Review]:
        """
        Scrape reviews from a Google Maps URL.

        Args:
            url: Google Maps URL
            store_name: Name of the store
            max_reviews: Maximum number of reviews to scrape

        Returns:
            List of Review objects
        """
        if max_reviews is None:
            max_reviews = self.config.scraping.max_reviews_per_store

        reviews = []

        try:
            # Navigate to reviews
            if not self.navigate_to_reviews(url):
                return reviews

            # Scroll to load more reviews
            max_scrolls = min(max_reviews // 10, 50)  # Approximately 10 reviews per scroll
            self.scroll_reviews(max_scrolls=max_scrolls)

            # Expand all reviews
            self.expand_all_reviews()

            # Extract reviews using modern Selenium syntax
            review_elements = self.driver.find_elements(
                By.XPATH,
                "//div[contains(@data-review-id, '') or contains(@class, 'review')]"
            )

            logger.info(f"Found {len(review_elements)} review elements")

            for idx, element in enumerate(review_elements[:max_reviews]):
                try:
                    review = self._extract_review_data(element, store_name, url)
                    if review:
                        reviews.append(review)
                except Exception as e:
                    logger.warning(f"Error extracting review {idx}: {e}")
                    continue

            logger.info(f"Successfully scraped {len(reviews)} reviews from {store_name}")

        except Exception as e:
            logger.error(f"Error scraping reviews: {e}")

        return reviews

    def _extract_review_data(
        self,
        element,
        store_name: str,
        store_url: str,
    ) -> Optional[Review]:
        """
        Extract review data from a review element.

        Args:
            element: Selenium WebElement containing review
            store_name: Name of the store
            store_url: URL of the store

        Returns:
            Review object or None if extraction fails
        """
        try:
            # Reviewer name
            try:
                reviewer_name = element.find_element(
                    By.XPATH, ".//div[contains(@class, 'name')]"
                ).text
            except NoSuchElementException:
                reviewer_name = "Anonymous"

            # Rating
            try:
                rating_element = element.find_element(
                    By.XPATH, ".//span[contains(@aria-label, 'stars') or contains(@role, 'img')]"
                )
                rating_text = rating_element.get_attribute("aria-label")
                # Extract number from "5 stars" or "5.0 stars"
                rating = float(rating_text.split()[0])
            except (NoSuchElementException, ValueError):
                rating = 0.0

            # Review text
            try:
                review_text = element.find_element(
                    By.XPATH, ".//span[contains(@class, 'review-text')]"
                ).text
            except NoSuchElementException:
                review_text = ""

            # Review date
            try:
                review_date = element.find_element(
                    By.XPATH, ".//span[contains(@class, 'date')]"
                ).text
            except NoSuchElementException:
                review_date = ""

            return Review(
                store_name=store_name,
                store_url=store_url,
                reviewer_name=reviewer_name,
                rating=rating,
                review_text=review_text,
                review_date=review_date,
                scraped_at=datetime.now(),
            )

        except Exception as e:
            logger.warning(f"Error extracting review data: {e}")
            return None


def scrape_store_reviews(
    store_url: str,
    store_name: str,
    max_reviews: Optional[int] = None,
    headless: bool = True,
) -> List[Review]:
    """
    Convenience function to scrape reviews from a single store.

    Args:
        store_url: Google Maps URL
        store_name: Name of the store
        max_reviews: Maximum number of reviews to scrape
        headless: Run browser in headless mode

    Returns:
        List of Review objects
    """
    with GoogleReviewsScraper(headless=headless) as scraper:
        return scraper.scrape_reviews(store_url, store_name, max_reviews)
