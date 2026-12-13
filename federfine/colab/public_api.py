"""Use the Colab CLI's authenticated session with a dedicated quota project."""

import argparse
from uuid import uuid4
import time

BASE = "https://colaboratory.googleapis.com/v1beta/"


def request(session, project, method, path, **kwargs):
    for attempt in range(5):
        response = session.request(
            method,
            (BASE.replace("v1beta/", "v1/") if path.startswith("operations/") else BASE)
            + path,
            headers={"x-goog-user-project": project},
            timeout=300,
            **kwargs,
        )
        if (
            response.status_code != 403
            or "USER_PROJECT_DENIED" not in response.text
            or attempt == 4
        ):
            break
        time.sleep(3)
    try:
        data = response.json()
    except ValueError:
        raise RuntimeError(
            f"Colab returned HTTP {response.status_code} without JSON"
        ) from None
    if "error" in data:
        error = data["error"]
        reasons = [
            item["reason"] for item in error.get("details", []) if "reason" in item
        ]
        raise RuntimeError(
            f"{error.get('status', error.get('code', 'Colab'))} {reasons}: {error.get('message')}"
        )
    response.raise_for_status()
    return data


def eligible(session, project):
    data = request(session, project, "GET", "runtimespecs")
    return [
        spec["key"]
        for spec in data.get("runtimeSpecs", [])
        if spec.get("eligible") and spec["key"]["accelerator"] in ("L4", "A100")
    ]


def allocate(session, project, name, gpu):
    key = next((k for k in eligible(session, project) if k["accelerator"] == gpu), None)
    if not key:
        raise RuntimeError(f"No eligible {gpu} spec")
    operation = request(
        session,
        project,
        "POST",
        "runtimes",
        params={"runtimeId": name, "requestId": str(uuid4())},
        json={"runtimeSpec": key},
    )
    print("Operation:", operation.get("name"), flush=True)
    deadline = time.monotonic() + 360
    while not operation.get("done"):
        if time.monotonic() > deadline:
            raise TimeoutError(f"Check Colab runtime {name}")
        time.sleep(5)
        operation = request(session, project, "GET", operation["name"])
    return operation["response"]["name"]


def connect(state, project, name):
    from datetime import datetime
    from colab_cli.state import SessionState

    runtime = request(state.client.session, project, "GET", "runtimes/" + name)
    info = runtime["connectionInfo"]
    state.store.add(
        SessionState(
            name=name,
            endpoint=name,
            url=info["url"],
            token=info["token"],
            token_expires_at=datetime.fromisoformat(
                info["expireTime"].replace("Z", "+00:00")
            ),
            accelerator=runtime["runtimeSpec"]["accelerator"],
        )
    )


if __name__ == "__main__":
    from colab_cli.common import state
    from google.auth.transport.requests import Request

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument(
        "action",
        choices=["specs", "new", "stop", "connect"],
        nargs="?",
        default="specs",
    )
    parser.add_argument("name", nargs="?")
    parser.add_argument("--gpu", choices=["L4", "A100"], default="L4")
    args = parser.parse_args()
    session = state.client.session
    session.credentials.refresh(Request())
    if args.action == "specs":
        print(eligible(session, args.project))
    elif (
        not args.name
        or not args.name.startswith("federfine-")
        or not args.name.replace("-", "").isalnum()
    ):
        parser.error("Expected a federfine- runtime name")
    elif args.action == "stop":
        request(
            session,
            args.project,
            "DELETE",
            "runtimes/" + args.name,
            params={"allowMissing": "true"},
        )
        state.store.remove(args.name)
    else:
        if args.action == "new":
            allocate(session, args.project, args.name, args.gpu)
        connect(state, args.project, args.name)
