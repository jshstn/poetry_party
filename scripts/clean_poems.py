#!/usr/bin/env python3
#Author: James Shatalov-Stein
import re
import sys
def remove_footnotes_and_line_numbers(text):
    """This function replaces the numerical indicators of footnotes from the scraped poems
    It additionally removes line numbers, which some of the source documents indicate."""
    notes = re.compile(r'\[\d\]|\[\d\d\]')
    # The below is 1-3 digits because I don't want it to replace years
    line_number = re.compile(r'\d{1,3}(\s)*')

    text = re.sub(notes, '', text)
    text = re.sub(line_number, '', text)
    return text.lstrip('.')

def remove_dates(text):
    """This removes dates, which are typically publishing dates. Convention dictates that
    numbers be written out as words in the actual verses."""
    year = re.compile(r'<*\d\d\d\d')
    full_date = re.compile(r'(\d |\d\d )(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря) \d{4}')
    month_year = re.compile(r'((Я|я)нварь|(Ф|ф)евраль|(М|м)арт|(А|а)прель|(М|м)ай|(И|и)юнь|(И|и)юль|(А|а)вгуст|(С|с)ентябрь|(О|о)ктябрь|(Н|н)оябрь|(Д|д)екабрь) \d{4}')
    date = re.compile(r'(\d |\d\d )(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)')

    # The order of these statements is important. One must start from the longest date matches
    # and go to the shortest
    text = re.sub(full_date, '', text)
    text = re.sub(month_year, '', text)
    text = re.sub(date, '', text)
    text = re.sub(year, '', text)

    return text

def remove_bracket_messes(text):
    """There are some messy items written in brackets. They need to be removed."""
    bracket_monsters = re.compile(r'(<|\[)[^а-яА-Я]+(>|\])')
    text = re.sub(bracket_monsters, '', text)
    bracket_gods = re.compile(r'(<|\[)([а-яА-Я]+)(>|\])')
    text = re.sub(bracket_gods, r'\2', text)
    text = re.sub('[<>\[\]]', '', text)
    return text

def clean_midword_punct(text):
    """I don't remember now the examples that I saw in the text, but there were some
    with unpleasant mid-word punctuation marks that caused me trouble."""
    midword_punct = re.compile('\w+(\.)\w+')
    text = text.strip()
    text = text.lstrip('.')
    try:
        print(re.match(midword_punct, text).group(0) ,file=sys.stderr)
    except AttributeError as e:
        print(f'There was an error looking for midword punctuation: {e}', file=sys.stderr)

    text = re.sub(midword_punct, '', text)
    return text

if __name__ == '__main__':
    with open(sys.argv[1], 'rt') as f:
        text = f.read().strip()

    text = remove_footnotes_and_line_numbers(remove_dates(text))
    text = remove_bracket_messes(text)
    text = clean_midword_punct(text)
    print(text)


