#!/usr/bin/env python3
#Author: James Shatalov-Stein
import requests
import bs4
import sys

LANGUAGE = 'ru'
def get_rel_links(page_url):
	page = requests.get(page_url)
	page_tree = bs4.BeautifulSoup(page.text, features="lxml")
	links = page_tree.find_all("a", href=True)
	for link in links:
		if link['href']:
			if link['href'].startswith("/wiki/"):
				yield link['href']
			# if link['href'].startswith('http'):
			#	break

def make_rel_abs(relative_links):
	return [f"https://{LANGUAGE}.wikisource.org" + link for link in relative_links]

if __name__ == '__main__':
	import argparse
	parser = argparse.ArgumentParser()
	parser.add_argument("link_collection")
	args = parser.parse_args()
	for link in make_rel_abs(get_rel_links(args.link_collection)):
		print(link)
