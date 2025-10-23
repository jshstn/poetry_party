#Author: James Shatalov-Stein
# pip install sparqlwrapper
# https://rdflib.github.io/sparqlwrapper/

import sys
from SPARQLWrapper import SPARQLWrapper, JSON
import json
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('author_qid')
parser.add_argument('--language', '-l', default='ru', help='two letter language code')
args = parser.parse_args()

endpoint_url = "https://query.wikidata.org/sparql"

query = '''SELECT ?paper ?paperLabel ?wikisourceSitelink
WHERE
{
  ?paper wdt:P50 wd:''' + str(args.author_qid) + ''';
         wdt:P31 wd:Q482.
  
  ?wikisourceSitelink schema:isPartOf [ wikibase:wikiGroup "wikisource" ];
                      schema:inLanguage "''' + args.language + ''' ";
                      schema:about ?paper.
  SERVICE wikibase:label { bd:serviceParam wikibase:language "''' + args.language + '''" }
}
'''


def get_results(endpoint_url, query):
    user_agent = "poetry-collector/%s.%s" % (sys.version_info[0], sys.version_info[1])
    # TODO: adjust user agent; see https://w.wiki/CX6
    sparql = SPARQLWrapper(endpoint_url, agent=user_agent)
    sparql.setQuery(query)
    sparql.setReturnFormat(JSON)
    return sparql.query().convert()

if __name__ == '__main__':
    results = get_results(endpoint_url, query)

    for result in results["results"]["bindings"]:
        print(json.dumps(result))
