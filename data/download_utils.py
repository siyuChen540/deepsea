"""
Data Download Utilities

Tools for downloading ocean color satellite data from various sources:
- NASA Ocean Color Web (MODIS Aqua)
- ESA Copernicus Data Space (Sentinel-3 OLCI)
- NSOAS (HY-1C)

Requirements:
- earthaccess: For NASA data access
- sentinelsat or cdse: For Copernicus data access
"""

import os
import logging
from datetime import datetime, timedelta
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)


def download_modis_l3(
    output_dir: str,
    start_date: str = "2003-01-01",
    end_date: str = "2023-12-31",
    temporal_resolution: str = "8D",
    spatial_resolution: str = "4km",
    variables: List[str] = None,
) -> List[str]:
    """
    Download MODIS Aqua Level-3 mapped data from NASA Ocean Color Web.
    
    Uses earthaccess library for authentication and download.
    
    Args:
        output_dir: Directory to save downloaded files
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        temporal_resolution: "8D" (weekly), "MO" (monthly), "DAY"
        spatial_resolution: "4km" or "9km"
        variables: List of variables (e.g., ["RRS", "SST"])
    Returns:
        List of downloaded file paths
    """
    if variables is None:
        variables = ["RRS", "SST"]
    
    os.makedirs(output_dir, exist_ok=True)
    downloaded = []
    
    try:
        import earthaccess
        
        # Authenticate with NASA Earthdata
        earthaccess.login(strategy="environment")  # Uses .netrc or env vars
        
        for var in variables:
            # Search for MODIS Aqua L3 data
            short_name = f"MODISA_L3m_{temporal_resolution}_{var}"
            
            results = earthaccess.search_data(
                short_name=short_name,
                temporal=(start_date, end_date),
            )
            
            logger.info(f"Found {len(results)} granules for {var}")
            
            # Download
            files = earthaccess.download(results, output_dir)
            downloaded.extend(files)
            
    except ImportError:
        logger.warning(
            "earthaccess not installed. Install with: pip install earthaccess\n"
            "Alternative: Download manually from https://oceancolor.gsfc.nasa.gov/l3/"
        )
        _print_manual_download_instructions("modis", output_dir)
    except Exception as e:
        logger.error(f"Download failed: {e}")
        _print_manual_download_instructions("modis", output_dir)
    
    return downloaded


def download_sentinel3_olci(
    output_dir: str,
    start_date: str = "2016-04-01",
    end_date: str = "2023-12-31",
    region: Tuple[float, float, float, float] = (109.0, 18.0, 118.0, 24.0),
    product_type: str = "OL_2_WFR___",
) -> List[str]:
    """
    Download Sentinel-3 OLCI data from Copernicus Data Space.
    
    Args:
        output_dir: Directory to save downloaded files
        start_date: Start date
        end_date: End date
        region: (lon_min, lat_min, lon_max, lat_max) bounding box
        product_type: OLCI product type
    Returns:
        List of downloaded file paths
    """
    os.makedirs(output_dir, exist_ok=True)
    downloaded = []
    
    try:
        # Option 1: Using Copernicus Data Space Ecosystem API
        import requests
        
        logger.info(
            "For Sentinel-3 OLCI data, use Copernicus Data Space:\n"
            "1. Register at https://dataspace.copernicus.eu/\n"
            "2. Use the OData API or the Browser interface\n"
            f"3. Search for product type: {product_type}\n"
            f"4. Region: {region}\n"
            f"5. Date range: {start_date} to {end_date}"
        )
        
    except Exception as e:
        logger.error(f"Download failed: {e}")
    
    _print_manual_download_instructions("sentinel3", output_dir)
    return downloaded


def download_hy1c(
    output_dir: str,
    start_date: str = "2018-09-01",
    end_date: str = "2023-12-31",
    region: Tuple[float, float, float, float] = (109.0, 18.0, 118.0, 24.0),
) -> List[str]:
    """
    Download HY-1C ocean color data from NSOAS.
    
    Args:
        output_dir: Directory to save downloaded files
        start_date: Start date
        end_date: End date
        region: Bounding box
    Returns:
        List of downloaded file paths
    """
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(
        "HY-1C data can be obtained from:\n"
        "1. National Satellite Ocean Application Service (NSOAS)\n"
        "   Website: https://osdds.nsoas.org.cn/\n"
        "2. Register for an account and submit data request\n"
        f"3. Region: {region}\n"
        f"4. Date range: {start_date} to {end_date}\n"
        "5. Product: L2 Ocean Color (COCTS/CZI)"
    )
    
    return []


def _print_manual_download_instructions(source: str, output_dir: str):
    """Print manual download instructions."""
    instructions = {
        "modis": (
            "\n=== Manual Download Instructions for MODIS Aqua L3 ===\n"
            "1. Visit: https://oceancolor.gsfc.nasa.gov/l3/\n"
            "2. Select: MODIS-Aqua → Level-3 Mapped\n"
            "3. Choose: 8-Day composite, 4km resolution\n"
            "4. Variables: Rrs (Remote Sensing Reflectance), SST\n"
            "5. Download and place files in: {}\n"
            "\nAlternatively, use wget with NASA Earthdata credentials:\n"
            "wget --load-cookies ~/.urs_cookies --save-cookies ~/.urs_cookies "
            "--auth-no-challenge=on --keep-session-cookies "
            "https://oceandata.sci.gsfc.nasa.gov/ob/getfile/AQUA_MODIS.YYYYMMDD.L3m.8D.RRS.Rrs_443.4km.nc"
        ),
        "sentinel3": (
            "\n=== Manual Download Instructions for Sentinel-3 OLCI ===\n"
            "1. Visit: https://dataspace.copernicus.eu/\n"
            "2. Register for a free account\n"
            "3. Use the Copernicus Browser to search for:\n"
            "   - Mission: Sentinel-3\n"
            "   - Product: OL_2_WFR (Water Full Resolution)\n"
            "   - Region: South China Sea (109-118E, 18-24N)\n"
            "4. Download and place files in: {}\n"
            "\nAlternatively, use the OData API:\n"
            "curl 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products?"
            "$filter=Collection/Name eq \"SENTINEL-3\" and ...'"
        ),
    }
    
    msg = instructions.get(source, "No instructions available")
    logger.info(msg.format(output_dir))
    print(msg.format(output_dir))
