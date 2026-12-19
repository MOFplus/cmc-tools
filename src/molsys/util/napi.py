#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
               napi implements XMLRPC-free (!) new api to access FF params on MOFplus

(C) RS RUB 2024 ... this is currently experimental code

    RS RUB 2026: server is ffdb.aci.rub.de (FastAPI); the support for the old www.mofplus.org (web2py)
                 server (~/.mofplusrc, TLS cipher fix) was removed (the FF data is no longer there)

"""

import requests
from requests.auth import HTTPBasicAuth as httpauth
from urllib.parse import urlunparse, urlencode, urlparse
import os
import stat
import json
import io
import configparser

import logging
from molsys.util.aftypes import aftype
import molsys

logger = logging.getLogger("mofplus")
shandler = logging.StreamHandler()
formatter = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%m-%d %H:%M"
)
shandler.setFormatter(formatter)
logger.addHandler(shandler)

bodymapping = {1: "onebody", 2: "twobody", 3: "threebody", 4: "fourbody"}


def unlist(l, field):
    return {e[field]: e for e in l}


######################## server settings and credentials per server ##############################
#
# ~/.mofplus.ini (INI file, should be readable only by you: chmod 600) with one section per server.
# The section name is an alias that can be used as server name, url is the base url of the server.
# For the new ffdb server the token is used as password (HTTP Basic with login + token).
#
#   [default]
#   server = ffdb                 # used if no server is given (or env MFPSERVER)
#
#   [ffdb]
#   url = https://ffdb.aci.rub.de
#   user = your.name@rub.de
#   token = ffdb_xxxxxxxx
#   ca = ~/ffdb_root.crt          # optional: CA file to verify the server (or verify = false)
#   proxy = socks5h://localhost:1080   # optional: proxy for this server only (socks needs PySocks)
#
# Lookup of credentials for a server: section of ~/.mofplus.ini -> environment variables MFPUSER/MFPPW
#
# Without credentials napi connects as guest: the ffdb server gives read access to the public FFs
# without login (from anywhere; logins and tokens only work from the CMC group network).
# So without any ~/.mofplus.ini napi connects to ffdb.aci.rub.de (DEFAULT_SERVER) as guest.

DEFAULT_SERVER = "https://ffdb.aci.rub.de"
CONFIG_FILE = "~/.mofplus.ini"


def read_config(configfile=None):
    """read the server config (empty config if the file does not exist)"""
    fname = os.path.expanduser(configfile if configfile is not None else CONFIG_FILE)
    # no interpolation: passwords may contain %
    cfg = configparser.ConfigParser(inline_comment_prefixes=("#", ";"), interpolation=None)
    if os.path.exists(fname):
        if os.stat(fname).st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            logger.warning("%s contains credentials and is readable by others: chmod 600 %s", fname, fname)
        cfg.read(fname)
    return cfg


def _find_section(cfg, server):
    """find the config section for server (alias, section with matching url netloc, or netloc as section name)"""
    if server in cfg.sections():
        return cfg[server]
    netloc = urlparse(server if "://" in server else "https://" + server).netloc
    for s in cfg.sections():
        if urlparse(cfg[s].get("url", "")).netloc == netloc or s == netloc:
            return cfg[s]
    return None


def server_settings(server=None, configfile=None):
    """
    resolve the settings for a server

    Args:
        server (str): alias (section in ~/.mofplus.ini) or url/hostname of the server
                      default: env MFPSERVER -> [default] server in ~/.mofplus.ini -> ffdb.aci.rub.de
        configfile (str): alternative config file

    Returns:
        dict with scheme, netloc, path, verify, username, pw, source (where the credentials came from)
        username/pw are None if no credentials were found
    """
    cfg = read_config(configfile)
    if server is None:
        server = os.environ.get("MFPSERVER") or cfg.get("default", "server", fallback=DEFAULT_SERVER)
    section = _find_section(cfg, server)
    url = section.get("url", server) if section is not None else server
    if "://" not in url:
        url = "https://" + url
    u = urlparse(url)
    settings = {
        "scheme": u.scheme,
        "netloc": u.netloc,
        "path": u.path if u.path not in ("", "/") else "/ff/",
        "verify": True,
        "proxy": None,
        "username": None,
        "pw": None,
        "source": None,
    }
    if section is not None:
        if "ca" in section:
            settings["verify"] = os.path.expanduser(section["ca"])
        elif "verify" in section:
            settings["verify"] = section.getboolean("verify")
        settings["proxy"] = section.get("proxy")
        if "user" in section:
            settings["username"] = section["user"]
            settings["pw"] = section.get("token", section.get("password"))
            settings["source"] = f"{CONFIG_FILE} [{section.name}]"
    if settings["username"] is None and "MFPUSER" in os.environ:
        settings["username"] = os.environ["MFPUSER"]
        settings["pw"] = os.environ.get("MFPPW")
        settings["source"] = "environment variables MFPUSER/MFPPW"
    return settings

class api:
    """
    New API based on http requests and json parsing using the REST API of web2py (avoiding xmlrpc)

    """

    def __init__(
        self,
        loglevel=logging.WARNING,
        scheme="https",
        netloc="ffdb.aci.rub.de",
        path="/ff/",
        timeout=5,
        verify=True,  # this is True by default but SSL cert fails can be bypassed with False
        proxy=None,  # proxy url for this connection only, e.g. socks5h://localhost:1080
    ):
        logger.setLevel(loglevel)
        self.scheme = scheme
        self.netloc = netloc
        self.timeout = timeout
        self.verify = verify
        self.last_error = None  # message of the last failed send_data (e.g. "No write access to fit 92")
        self.path = path  # this could be changed to a user login api
        # all requests go through this session (verify, proxy)
        self.session = requests.Session()
        self.session.verify = verify
        if proxy is not None:
            self.session.proxies = {"http": proxy, "https": proxy}
        return

    @classmethod
    def open(cls, server=None, username=None, pw=None, configfile=None, verify=None, **kwargs):
        """
        create an api object for a server and connect with the credentials for this server
        (see server_settings for how server and credentials are resolved)

        Args:
            server (str): alias in ~/.mofplus.ini or url, default see server_settings
            username, pw (str): explicit credentials (override the lookup)
            configfile (str): alternative config file
            verify (bool or str): override the verify setting (e.g. path of a CA file)
            **kwargs: passed to api() (e.g. loglevel, timeout)

        Returns:
            api: connected api object

        Without credentials the connection is made as guest (no login): the ffdb server allows reading
        the public FFs without login.

        Raises:
            ConnectionError if the connection fails
        """
        s = server_settings(server, configfile)
        if verify is not None:
            s["verify"] = verify
        a = cls(scheme=s["scheme"], netloc=s["netloc"], path=s["path"], verify=s["verify"], proxy=s["proxy"], **kwargs)
        if username is not None:
            s["username"], s["pw"], s["source"] = username, pw, "arguments"
        if s["username"] is None:
            s["source"] = "none (guest: public FFs, read only)"
        a.credentials_source = s["source"]
        if a.connect(s["username"], s["pw"]) is None:
            raise ConnectionError(f"Connection to {s['scheme']}://{s['netloc']} failed (credentials from {s['source']})"
                                  + (f": {a.last_error}" if a.last_error else ""))
        return a

    @property
    def url(self):
        return f"{self.scheme}://{self.netloc}{self.path}"

    def connect(self, username, pw):
        """connect with username and token/password, or as guest (no login) if username is None"""
        self.username = username
        self.pw = pw
        self.auth = httpauth(self.username, self.pw) if username is not None else None
        self.timeout = 5
        return self.check_connection()

    @property
    def is_guest(self):
        return self.auth is None

    def _http_error(self, response, urlp):
        """log a failed request with the message of the server (e.g. why the access was refused)"""
        try:
            detail = response.json().get("detail", "")
        except ValueError:
            detail = response.text.strip()[:200]
        self.last_error = f"HTTP status {response.status_code}" + (f": {detail}" if detail else "")
        logger.error("HTTP request to %s failed with status code %s%s", urlp, response.status_code,
                     f": {detail}" if detail else "")

    def get_response(self, func, plug="gen", all=False, **params):
        urlp = self.scheme + "://" + self.netloc + self.path + plug
        if type(func) == type([]):
            reskey = func[0]
            urlp += "/" + "/".join(func)  # need leading slash
        elif type(func) == type(""):
            reskey = func
            urlp += "/" + func
        else:
            logger.error("Wrong type for func")
            return None
        logger.info("URL: %s", urlp)
        response = self.session.get(
            urlp, auth=self.auth, params=params, timeout=self.timeout, verify=self.verify
        )
        if response.status_code == 200:
            if response.json()["status"] == "OK":
                if all:
                    return response.json()
                else:
                    return response.json()[reskey]
            else:
                logger.error("Error in response: %s", response.json())
                return None
        else:
            self._http_error(response, urlp)
            return None

    def get_response_file(self, fname):
        urlp = self.scheme + "://" + self.netloc + "/ff/get_file/" + fname
        logger.info("URL: %s", urlp)
        response = self.session.get(urlp, auth=self.auth, timeout=self.timeout, verify=self.verify)
        if response.status_code == 200:
            return response.text
        else:
            self._http_error(response, urlp)
            return None

    def send_data(self, func, params, plug="gen"):
        urlp = self.scheme + "://" + self.netloc + self.path + plug
        if type(func) == type([]):
            urlp += "/" + "/".join(func)  # need leading slash
            reskey = func[0]
        elif type(func) == type(""):
            urlp += "/" + func
            reskey = func
        else:
            logger.error("Wrong type for func")
            return None
        logger.info("URL: %s", urlp)
        self.last_error = None
        response = self.session.post(
            urlp, auth=self.auth, params=params, timeout=self.timeout, verify=self.verify
        )
        if response.status_code == 200:
            if response.json()["status"] == "OK":
                if reskey in response.json():
                    return response.json()[reskey]
                return response.json()
            else:
                self.last_error = response.json()["status"]
                logger.error("Error in response: %s", response.json())
                return None
        else:
            self._http_error(response, urlp)
            logger.error(f" -- Request URL: {urlp}")
            logger.error(f" -- Request params: {params}")
            return None

    def check_connection(self):
        """
        Method to check if the connection to MOFPLUS is working

        Returns:
            bool: True if connection is working, False otherwise
        """
        return self.get_response("check")

    def get_special_atypes(self):
        """
        Method to get the special atom types

        from MOFplus we get a list of tuples with (atype,fragtype,sptype) which we convert to a dict

        Returns:
            dict: dictionary with a list of special atom types as aftypes
        """
        raw = self.get_response("special_atypes")
        # convert atype,frag tuples to atype objects
        spatypes = {}
        for e in raw:
            if e[2] in spatypes.keys():
                spatypes[e[2]].append(aftype(e[0], e[1]))
            else:
                spatypes[e[2]] = [aftype(e[0], e[1])]
        return spatypes

    def get_FF(self):
        raw = self.get_response("FF")
        return unlist(raw, "name")

    def get_FFrefs(self, **query):
        raw = self.get_response("FFrefs", **query)
        refs = {e["name"]: e for e in raw}
        return refs

    def get_FFfits(self, **query):
        fits = self.get_response("FFfits", **query)
        return fits

    def set_FFfit(self, ffid, f):
        if "id" in f:
            del f["id"]
        f["FFID"] = ffid
        # some fields need to be json format ... it seesm we do not get the right format back from the server
        # TODO: this could be checked server side where we know the field types .. probably web2py has a method for that
        for field in ["settings", "active", "upgrades", "atfix"]:
            if field in list(f.keys()):
                if f[field] != None:
                    f[field] = json.dumps(f[field])
                else:
                    del f[field]
        ret = self.send_data("FFfits", f)
        if ret is not None:
            if len(ret["errors"]) > 0:
                logger.error("Errors in setting fit: %s", ret["errors"])
                return None
            return ret["id"]
        return None

    def get_FFfrags_all(self, **query):
        """get all fragments from DB

        TODO: this is using the old plug "gen" and should be adapted ... for assignement we use
            this function but for fragementize the new one

        Returns:
            dict: dictionary mapping id on entry
        """
        raw = self.get_response("FFfrags", **query)
        frags = {e["id"]: e for e in raw}
        return frags

    def get_FFfrags(self, vtypes):
        # this is a hack .. there should be a better option
        # reason: on server side we use belongs() which fails if the length of vtypes is 1
        #         so we add a dummy entry that will never occur .. fixes the problem
        #        this is a hack and should be fixed on server side
        if len(vtypes) == 1:
            vtypes.append("xxx")
        data = self.get_response("frags", plug="frags", atypes=vtypes)
        return data

    def get_atypes(self, **query):
        """get all atypes from the DB

        Returns:
            dict: dict mapping id on name
        """
        raw = self.get_response("atypes", **query)
        atypes = {e["id"]: e["name"] for e in raw}
        return atypes

    def get_refs_from_frags(self, frags):
        return self.get_response("refs4frags", frags=",".join(frags))

    def get_frags_from_refs(self, refs):
        return self.get_response("refs4frags", refs=",".join(refs))

    def get_atypes_from_refs(self, refs):
        return self.get_response("refs4atypes", refs=",".join(refs))

    def get_mol_from_db(self, fname, as_string=False):
        s = self.get_response_file(fname)
        if as_string:
            return s
        m = molsys.mol.from_string(s)
        return m

    def get_params(self, ric, fitid):
        raw = self.get_response(["params", ric, str(fitid)])
        return raw

    def set_params(self, ric, fitid, params):
        # enforce fitID (especially if it is missing)
        params["fitID"] = fitid
        # delte the id if it exists
        if "id" in params:
            del params["id"]
        # convert the params to json
        assert "params" in params, "No params!!"
        params["params"] = json.dumps(params["params"])
        assert ric in ("bnd", "ang", "dih", "oop", "cha", "vdw"), "Unknown ric"
        ret = self.send_data(["set_params", ric], params)
        if ret == None:
            logger.error("Error in set_params")
            return None
        return ret["id"]

    def update_params(self, ric, fitid, pid, params):
        # pid is the ID of the params which shoudl exist .. from get_params
        # instead of deleting "id" as in set_params we add/overwrite it explicit
        # ideally your params dict only contains the entries that need to be updated
        params["fitID"] = fitid
        params["id"] = pid
        if "params" in params:
            params["params"] = json.dumps(params["params"])
        assert ric in ("bnd", "ang", "dih", "oop", "cha", "vdw"), "Unknown ric"
        ret = self.send_data(["set_params", ric], params)
        if ret == None:
            logger.error("Error in update_params")
            return None
        return ret

    def add_atype(self, name):
        """
        add a new atom type name to the DB (e.g. an unspecified c3_c2x1 for a param)

        needs write access to at least one FF; the server checks the name (like molsys.util.aftypes)

        Returns:
            int: id of the atom type (also if it existed already) or None on error (see last_error)
        """
        ret = self.send_data("add_atype", {"name": name})
        if ret is None:
            logger.error("Error in add_atype")
            return None
        return ret["id"]

    def delete_params(self, ric, ids):
        ret = self.send_data(["del_params", ric], {"ids": ids})
        return ret

    def upload_frag(self, name, mol, priority=None, comment=""):
        """
        Upload a fragment to MOFplus

        Important: the mol object must have proper atom types (hydrogen replaced as x)
                and the annotations in the atomtypes must be set with %

        Args:
            name (str): name of the fragment
            mol (mol object): mol object to uplaod
            priority (int, optional): priority of the fragment. Defaults to None (use non hydrogen atom count).

        Returns:
            dict: response from the server
        """
        molbstring = mol.to_string(ftype="mfpx").encode("utf-8")
        fname = name + ".mfpx"
        f = io.BytesIO(molbstring)
        files = {"mfpx": (fname, f)}
        if priority is None:
            # use the number of non-hydrogen atoms as priority
            priority = len([a for a in mol.elems if a != "x"])
        else:
            logger.warning("Priority is set to %d", priority)
        assert priority >= 0, "Priority must be a non-negative integer"
        atypes = [at.split("_")[0] for at in mol.atypes if at[0] != "x"]
        atypes = list(set(atypes))
        annotate = {i: at for i, at in enumerate(mol.atypes) if at[0] != "x" and "%" in at}
        urlp = self.scheme + "://" + self.netloc + self.path + "frags/upload"
        data = {
            "name": name,
            "priority": priority,
            "atypes": atypes,
            "annotate": json.dumps(annotate),
            "comment": comment,
        }
        response = self.session.post(
            urlp, auth=self.auth, files=files, data=data, timeout=self.timeout, verify=self.verify
        )
        if response.status_code == 200:
            if response.json()["status"] == "OK":
                logger.info("Fragment %s uploaded successfully", name)
                return response.json()
            else:
                logger.error("Error in response: %s", response.json())
                return None
        else:
            self._http_error(response, urlp)
            return None

    ####################  topoqeq stuff ##########################

    def get_topoqeq_fits(self, **query):
        """
        Get the topoqeq fits from MOFplus

        Args:
            **query: query parameters to filter the fits

        Returns:
            dict: dictionary with the topoqeq fits
        """
        raw = self.get_response("topoqeq_fit", **query)
        fits = {e["name"]: e for e in raw}
        return fits

    def get_topoqeq_par(self, fitid, atypes):
        """
        Get the topoqeq parameters for a fit

        Args:
            fitid (int): ID of the fit
            atypes (list): list of atom types to get the parameters for

        Returns:
            dict: dictionary with the topoqeq parameters
        """
        raw = self.get_response("topoqeq_par", fitid=fitid, atypes=atypes)
        params = {}
        for e in raw:
            params[e["atype"]] = [e["sigma"], e["Jii"], e["Xi"]]
        return params


######################## common connect for scripts ##############################


def add_server_args(parser):
    """add the common --server and --ca options to an argparse parser (use with connect(args.server, args.ca))"""
    parser.add_argument(
        "--server",
        type=str,
        default=None,
        help=f"FF server: alias from {CONFIG_FILE} or URL (default: env MFPSERVER, [default] in {CONFIG_FILE}, ffdb.aci.rub.de)",
    )
    parser.add_argument(
        "--ca",
        type=str,
        default=None,
        help="CA certificate file to verify the server (overrides ca/verify of the config)",
    )
    return parser


def connect(server=None, ca=None, interactive=True, verbose=True, ask=None, configfile=None, exit_on_error=True, **kwargs):
    """
    common connect for scripts: resolve server and credentials (see server_settings), ask for missing
    credentials, connect and report what is going on

    (library code should use api.open which never asks/prints and always raises on errors)

    Args:
        server (str): alias in ~/.mofplus.ini or url (default see server_settings)
        ca (str): CA file to verify the server certificate
        interactive (bool): ask for username/password if no credentials are found
        verbose (bool): print where we connect to and where the credentials come from
        ask (callable): ask(prompt, secret) -> str, default input()/getpass (e.g. use prompt_toolkit)
        configfile (str): alternative config file
        exit_on_error (bool): print the error and sys.exit(1) instead of raising
        **kwargs: passed to api() (e.g. loglevel, timeout)

    Returns:
        api: connected api object
    """
    import sys
    import getpass

    if ask is None:
        def ask(prompt, secret=False):
            return getpass.getpass(prompt) if secret else input(prompt)

    s = server_settings(server, configfile)
    username, pw, source = s["username"], s["pw"], s["source"]
    if verbose:
        print(f"\nConnecting to MOFplus API at {s['scheme']}://{s['netloc']}{s['path']}\n")
    try:
        a = api(scheme=s["scheme"], netloc=s["netloc"], path=s["path"], verify=ca if ca is not None else s["verify"], proxy=s["proxy"], **kwargs)
        if username is None:
            # no credentials: try as guest first (ffdb: public FFs, read only, also from outside the CMC group network)
            if verbose:
                print(f" -- no credentials for {s['netloc']} in {CONFIG_FILE} or MFPUSER/MFPPW\n"
                      " -- trying to connect as guest (public force fields, read only)")
            if a.connect(None, None) is not None:
                source = "none (guest: public FFs, read only)"
            elif not interactive:
                raise ConnectionError(f"connection to {s['netloc']} as guest failed"
                                      + (f" ({a.last_error})" if a.last_error else ""))
            else:
                username = ask("Username: ", False)
                pw = ask("Password/token: ", True)
                source = "prompt"
        if username is not None:
            if verbose:
                print(f" -- Got credentials for {username} from {source}\n -- trying to connect")
            if a.connect(username, pw) is None:
                raise ConnectionError(f"login to {s['netloc']} as {username} (credentials from {source}) failed"
                                      + (f": {a.last_error}" if a.last_error else ""))
    except (ValueError, ConnectionError, requests.exceptions.RequestException) as e:
        if not exit_on_error:
            raise
        print(f" -- Connection failed: {e}")
        sys.exit(1)
    a.credentials_source = source
    if verbose:
        print(" -- Connection successful\n")
    return a
