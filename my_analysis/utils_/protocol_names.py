"""
the same protocol can have different names depending on the recording
    (e.g. "static-patch" in the old vision-survey, "protocol-center-patch" in the new one)

use one name in the analysis scripts (the keys of PROTOCOL_ALIASES, or any alias),
    and get the name of the protocol in each file with `protocol_name(data, protocol)`:

    from utils_.protocol_names import protocol_name
    ep = EpisodeData(data, protocol_name=protocol_name(data, 'static-patch'), ...)
"""

PROTOCOL_ALIASES = {
    'static-patch'            : ['static-patch', 'protocol-center-patch', 'center-patch'],
    'drifting-grating'        : ['drifting-grating', 'protocol-drifting-grating',
                                 'drifting-gratings', 'protocol-ff_drifting_grating'], # "s": Yann's data
    'drifting-surround'       : ['drifting-surround', 'protocol-drifting-surround'],
    'looming-stim'            : ['looming-stim', 'protocol-looming-stim', 'protocol-looming'],
    'Natural-Images-4-repeats': ['Natural-Images-4-repeats', 'protocol-natural-images',
                                 'natural-images'],
    'moving-dots'             : ['moving-dots', 'protocol-moving-dots'],
    'random-dots'             : ['random-dots', 'protocol-random-dots'],
    'grey-10min'              : ['grey-10min', 'protocol-grey-10min', 'protocol-grey-screen'],
    'black-2min'              : ['black-2min', 'protocol-black-2min'],
    'quick-spatial-mapping'   : ['quick-spatial-mapping', 'protocol-quick-spatial-mapping'],
}


def aliases(protocol):
    """ all the names of the protocol (protocol: a key of PROTOCOL_ALIASES or any alias) """
    for names in PROTOCOL_ALIASES.values():
        if protocol in names:
            return names
    return [protocol]


def protocol_name(data, protocol):
    """
    name of "protocol" in this recording (data: physion Data object)
        raises an error if none (or several) of its names are in the file
    """
    found = [str(p) for p in data.protocols if str(p) in aliases(protocol)]
    if len(found)!=1:
        raise ValueError('protocol "%s" (names: %s) %s in "%s", protocols: %s' %\
                (protocol, aliases(protocol),
                 'not found' if len(found)==0 else 'found several times',
                 data.filename if hasattr(data, 'filename') else '',
                 [str(p) for p in data.protocols]))
    return found[0]


def short_name(protocol):
    """ common name, e.g. for titles and file names ("protocol-center-patch" -> "static-patch") """
    for key, names in PROTOCOL_ALIASES.items():
        if protocol in names:
            return key
    return protocol
