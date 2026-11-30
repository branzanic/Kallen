"""Kallen: the atom-pair Green's function G_rs from OpenMolcas.

Two routes, one basis and one contraction:

    hf     unit-weight orbital sum, G_rs = SUM_k C_rk C_sk / (E_F - eps_k)
    dyson  pole-strength-weighted sum, G_rs = SUM_n d_r^n d_s^n / (E_F - E_n),
           with Dyson orbitals from RASSI and poles from CASPT2

Kallen is the OpenMolcas projection of HERMES: the NAO construction in kallen/nao is
generated from the HERMES source by tools/vendor_from_hermes.py and is not edited here.
"""
__version__ = "0.2.0"
