#!/usr/bin/env python3
import argparse

from inference import create_web_api


def parse_args():
	parser = argparse.ArgumentParser(description="Run the local demographic classifier API.")
	parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind to.")
	parser.add_argument("--port", type=int, default=5000, help="Port to run the API on.")
	return parser.parse_args()


if __name__ == "__main__":
	args = parse_args()
	app = create_web_api()
	app.run(host=args.host, port=args.port, debug=False)
