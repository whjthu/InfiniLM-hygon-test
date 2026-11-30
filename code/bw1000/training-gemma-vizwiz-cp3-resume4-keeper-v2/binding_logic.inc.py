

CP4_FAILED_REQUEST = "efdeb7c6b2714ca08b6d87663b3be548"
CP4_PARENT_BINDING_SHA = "c28ee832d0a424c8e8f061b6545164b370f21d47e60d6755f9256ad5df6fc214"


def cp4_binding_wire(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def exact_binding_derivation(value):
    parent = dict(value)
    parent_pin = parent.pop("parent_binding_SHA256", None)
    request = parent.get("request")
    parent["request"] = CP4_FAILED_REQUEST
    need(isinstance(request, str) and re.fullmatch("[a-f0-9]{32}", request)
         and request not in {CP4_FAILED_REQUEST, "9ce4db7d49844b228f511f863a9c8f5b"}
         and parent_pin == CP4_PARENT_BINDING_SHA
         and sha256(cp4_binding_wire(parent)).hexdigest() == CP4_PARENT_BINDING_SHA,
         "EXACT_REQUEST_ONLY_DERIVATION_FROM_ORIGINAL_CP4_BINDING")
    return parent
