
"""
Module to expose more detailed version info for the installed `numpy`
"""
version = "2.6.0"
__version__ = version
full_version = version

git_revision = "58ae584403051dcd2056843dab10787c4647df74"
release = 'dev' not in version and '+' not in version
short_version = version.split("+")[0]
