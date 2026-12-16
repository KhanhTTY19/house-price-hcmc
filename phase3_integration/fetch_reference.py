"""Download the official lists of administrative units (Statistics Office, web service DMDVHC) at four dates.

Old system: 30/06/2025, the last day before the merger, for the three old provinces that form the new TP.HCM;
31/12/2020 and 31/12/2024 for wards merged before that day but still used in listings.
New system: 05/12/2026, the last day of the listings.
Run once from the repository folder:  python phase3_integration/fetch_reference.py
"""
import os
import time
import urllib.request
import xml.etree.ElementTree as ET

import pandas as pd

URL = "https://danhmuchanhchinh.nso.gov.vn/DMDVHC.asmx"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference")


def call(op, **params):
    """One SOAP call -> list of rows (dict)."""
    body = "".join(f"<{k}>{v}</{k}>" for k, v in params.items())
    xml = ('<?xml version="1.0" encoding="utf-8"?><soap:Envelope xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/">'
           f'<soap:Body><{op} xmlns="http://tempuri.org/">{body}</{op}></soap:Body></soap:Envelope>')
    for attempt in range(4):                       # the server drops connections from time to time
        try:
            q = urllib.request.Request(URL, xml.encode("utf-8"), {"Content-Type": "text/xml; charset=utf-8", "SOAPAction": f"http://tempuri.org/{op}"})
            root = ET.fromstring(urllib.request.urlopen(q, timeout=120).read())
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(3)
    return [{c.tag: c.text for c in t} for t in root.iter("TABLE")]


if __name__ == "__main__":
    lists = {}
    for day in ("31/12/2020", "31/12/2024", "30/06/2025"):      # the two earlier dates: wards merged on 01/01/2021 and 01/01/2025
        d, m, y = day.split("/")
        lists[f"nso_old_units_{y}-{m}-{d}"] = [r for p in ("79", "74", "77") for r in
                                               call("DanhMucPhuongXa", DenNgay=day, Tinh=p, TenTinh="", QuanHuyen="", TenQuanHuyen="")]
    lists["nso_new_units_2026-12-05"] = call("DanhMucPhuongXa", DenNgay="05/12/2026", Tinh="79", TenTinh="", QuanHuyen="", TenQuanHuyen="")
    for name, rows in lists.items():
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(OUT, name + ".csv"), index=False, encoding="utf-8")
        print(name, df.shape, list(df.columns))
