"""Download Welburn's linkage inputs using an existing WRDS connection."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _wrds import export_query

RAW = Path(__file__).resolve().parent / "wrds_inputs"


def download_inputs(connection, gvkeys):
    """Use an open DB-API connection and the Welburn financial panel's firm IDs."""
    export_query(connection, RAW / "wrds_supply_chain_ids.csv.gz", """
        SELECT * FROM wrdsapps_link_supplychain.seglink
        WHERE srcdate BETWEEN DATE '2015-01-01' AND DATE '2019-12-31'
    """)
    export_query(connection, RAW / "wrds_company_subsidiaries.csv.gz", """
        SELECT cik,gvkey,accession,coname,fdate,rdate,secpdate,subsidiary_name,
               clean_company,location,country_code,subdiv_code,form,extype
        FROM wrdsapps_subsidiary.wrds_relationships
        WHERE fdate BETWEEN DATE '2014-01-01' AND DATE '2019-12-31'
          AND gvkey=ANY(%(gvkeys)s)
    """, {"gvkeys": list(gvkeys)})
    export_query(connection, RAW / "wrds_subsidiary_global_aliases.csv.gz", """
        SELECT cik,gvkey,accession,fdate,subsidiary_name,clean_company
        FROM wrdsapps_subsidiary.wrds_relationships
        WHERE fdate BETWEEN DATE '2014-01-01' AND DATE '2019-12-31'
    """)
