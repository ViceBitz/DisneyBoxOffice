import requests
from bs4 import BeautifulSoup
from imdb import IMDb
import pandas as pd
import re
import yfinance as yf

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

#Gets the IMDb id of a movie
def get_imdb_id(title):
    #Get IMDb id
    ia = IMDb()
    search = ia.search_movie(title)
    imdb_id = search[0].movieID
    return imdb_id

#Gets box office numbers of an IMDb movie
def get_box_office_data(imdb_id):
    #Scrapes domestic and worldwide gross for a movie from Box Office Mojo using id
    url = f"https://www.boxofficemojo.com/title/tt{imdb_id}/"
    headers = {'User-Agent': 'Mozilla/5.0'}
    response = requests.get(url, headers=headers)

    if response.status_code != 200:
        return {"error": "Failed to fetch page"}

    soup = BeautifulSoup(response.text, "html.parser")
    results = {}

    #Find 'All Releases' header and scrape div's underneath (domestic, international, worldwide)
    all_releases = soup.find("h2", string=re.compile("All Releases"))
    domestic = all_releases.find_next("div")
    international = domestic.find_next("div")
    worldwide = international.find_next("div")

    results["domestic"] = domestic.find_all("span")[-1].text.strip()
    results["international"] = international.find_all("span")[-1].text.strip()
    results["worldwide"] = worldwide.find_all("span")[-1].text.strip()

    return results

#Clean function: removes brackets, superscripts, and trims whitespace
def clean_title(title):
    if not isinstance(title, str):
        return ""

    title = re.sub(r'\[.*?\]', '', title)
    title = re.sub(r'[†‡*]', '', title)

    return title.strip()
"""
Scrapes N most recent disney releases from Wikipedia
"""

def scrape_disney_movies(N):
    # URL to the Wikipedia page with Disney films
    url = "https://en.wikipedia.org/wiki/List_of_Walt_Disney_Pictures_films"

    # Read all tables from the page
    tables = pd.read_html(url)

    # Collect only the tables that have 'Title' and 'Release date'
    film_tables = []
    for table in tables:
        if 'Title' in table.columns and 'Release date' in table.columns:
            film_tables.append(table[['Title', 'Release date']])

    # Concatenate all valid film tables
    df_disney = pd.concat(film_tables, ignore_index=True)

    # Rename and parse dates
    df_disney.columns = ['title', 'release_date']
    df_disney['title'] = df_disney['title'].apply(clean_title)
    df_disney['release_date'] = pd.to_datetime(df_disney['release_date'], errors='coerce')

    # Remove invalid dates and sort
    df_disney = df_disney.dropna(subset=['release_date']).sort_values('release_date')

    return df_disney.tail(N)

"""
Returns % change in stock price from close on `date` to `date + days_forward`.
"""
def get_stock_return(ticker, date, days_forward=7):
    
    date = pd.to_datetime(date)
    start = date.strftime('%Y-%m-%d')
    end = (date + pd.Timedelta(days=days_forward + 7)).strftime('%Y-%m-%d')  # Add buffer for weekends

    stock = yf.download(ticker, start=start, end=end, progress=False)

    # Find first trading day on or after release date
    after_release = stock[stock.index >= date]
    if len(after_release) < days_forward:
        return None  # Not enough trading data

    start_price = after_release.iloc[0]['Close']
    future_price = after_release.iloc[days_forward]['Close']

    return ((future_price - start_price) / start_price) * 100  # Percent return

showFileName = "show_data.csv"

"""
Main scrape method: Retrieves box office, id, and stock change data for each
show. Dumps invalid data. Saves into CSV.
"""
def scrape_all(N=5):
    movie_table = scrape_disney_movies(N)
    movie_table.insert(2, "box_office", None)
    movie_table.insert(3, "imdb_id", None)
    movie_table.insert(4, "stock_change", None)
    movie_table = movie_table.reset_index(drop=True)

    for index, row in movie_table.iterrows():
        title = row['title']
        release_date = row['release_date']
        imdb_id = get_imdb_id(title)
        box_office = -1

        print("Scraping",title)

        box_office_text = get_box_office_data(imdb_id)['worldwide'].replace('$', '').replace(',', '')
        if "–" not in box_office_text:
            box_office = int(box_office_text)

        movie_table.loc[index, 'imdb_id'] = imdb_id
        movie_table.loc[index, 'box_office'] = box_office
        movie_table.loc[index, 'stock_change'] = float(get_stock_return("DIS", release_date))

    movie_table = movie_table.loc[movie_table["box_office"] >= 0]
    movie_table = movie_table.reset_index(drop=True)
    movie_table.to_csv(showFileName)

    return movie_table

scrape_all(100)

#Plot and visualize
movie_table = pd.read_csv(showFileName)

x = movie_table[['box_office']].values / 1e9
y = movie_table['stock_change'].values

# Fit linear regression
model = LinearRegression()
model.fit(x, y)
y_pred = model.predict(x)
# Metrics
r2 = r2_score(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))

# Print fit info
print(f"Intercept: {model.intercept_:.4f}")
print(f"Coefficient: {model.coef_[0]:.4f}")
print(f"R²: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")


plt.figure(figsize=(8, 6))
# Scatterplot
plt.scatter(x, y, color='blue', label='Data')

# Regression line
plt.plot(x, y_pred, color='red', linewidth=2, label='Linear Fit')

# Labels
plt.xlabel('Box Office ($1B)')
plt.ylabel('DIS 5-Day Return (%)')
plt.title('Signal Strength vs. $DIS Return')
plt.grid(True)

# Metrics on plot
plt.text(0.05, 0.95, f'R² = {r2:.3f}\nRMSE = {rmse:.2f}', transform=plt.gca().transAxes,
         verticalalignment='top', bbox=dict(facecolor='white', edgecolor='gray'))

plt.legend()
plt.tight_layout()
plt.show()
