#Author: James Shatalov-Stein
'''Restricts a probability distribution of Russian words'''
from nltk import FreqDist

VOWELS = {"я", "а", "и", "ы", "е", "э", "ё", "о", "у", "ю"}

def restrict_syllables(freqdist:FreqDist, syllables:int) -> FreqDist:
    """Restricts a frequency distribution of Russian words to only those which
    contain the specified number of syllables"""
    right_syl = FreqDist()
    for token in freqdist:
        if count_syllables(token) == syllables:
            right_syl.update([token]*freqdist[token])
    return right_syl

def count_syllables(token:str) -> int:
    """Takes advantage of Russian orthography to easily count syllables in a token"""
    return len([v for v in token if v in VOWELS])

def ensure_rhyme(freqdist:FreqDist, rhyming_word:str) -> FreqDist:
    """a planned feature to ensure that all elements of the distribution
    rhyme with the provided word."""
    # Rhyme = from first vowel or rhyming word match and following consonants match.
    # Match loosely ая гк etc.
    pass
