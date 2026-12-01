#!/usr/bin/env python3
"""Download the Compustat quarterly revenue input for Stella using the WRDS client."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _wrds import download

SQL = """SELECT q.gvkey,q.datadate,q.datacqtr,q.datafqtr,q.fyearq,q.fqtr,q.fyr,
 q.rdq,q.indfmt,q.consol,q.popsrc,q.datafmt,q.curcdq,q.saleq,q.revtq,q.saley,
 c.conm,c.conml,c.costat,c.fic,c.loc,c.sic,c.naics
 FROM comp.fundq q LEFT JOIN comp.company c ON q.gvkey=c.gvkey
 WHERE q.indfmt='INDL' AND q.consol='C' AND q.datafmt='STD'
 AND q.popsrc='D' AND q.curcdq='USD'
 AND q.fyearq BETWEEN 1962 AND 2011 ORDER BY q.gvkey,q.datadate"""


if __name__ == "__main__":
    download(__file__, "stella_quarterly", SQL, subdirectory="wrds_inputs")
