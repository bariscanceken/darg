"""DARG edge AI: the offline assistant that runs on the phone (no internet, no server, no API).

Python side: builds the offline pack (AFAD passages and sentences with their vectors), fine-tunes and exports the
small E5 model the phone runs, and holds a reference implementation of the phone's answer algorithm, used for
measurement. The phone side lives in mobile/lib/edge/ and must give the same results (parity tests).
"""
