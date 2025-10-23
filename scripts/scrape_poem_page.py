#!/usr/bin/env python3
#Author: James Shatalov-Stein
import requests
from bs4 import BeautifulSoup
import re
import sys

def load_poem(poem_url):
	page = requests.get(poem_url)
	tree = BeautifulSoup(page.text, features='lxml')
	poem_block = tree.find('div', {"class": "drama text"})
	if not poem_block:
		poem_blocks = tree.find_all('div', {"class" : "poem"})
		poem_block = '\n'.join(block.text for block in poem_blocks)
	else:
		poem_block = poem_block.text
	if poem_block:
		return tree.head.title.text, poem_block
	return None, None

def trim_musor(poem):
	year  = re.search(r'\d\d\d\d', poem)
	if year:
		year = year.group(0)
		return poem[:poem.find(year)+4]
	return poem

if __name__ == "__main__":
	import argparse
	parser = argparse.ArgumentParser()
	parser.add_argument("poem_link")
	parser.add_argument("--output-dir", default='.')
	args = parser.parse_args()
	title, text = load_poem(args.poem_link)
	if text:
		try:
			with open(args.output_dir + "/" + title + ".txt", 'wt') as f:
				print(trim_musor(text), file=f)
		except FileNotFoundError:
			with open(args.output_dir + "/" + title[title.rfind('/')+1:] + ".txt", 'wt') as f:
				print(trim_musor(text), file=f)
	else:
		print(args.poem_link, file=sys.stderr)
