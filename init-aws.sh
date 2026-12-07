#!/bin/bash
echo "----------- Initializing LocalStack Storage & Queues -----------"

# 1. Create the dead-letter queue first, so we can reference its ARN in the
#    redrive policy below. Without a DLQ, a poison-pill PDF (one that always
#    fails to parse/embed) would be redelivered forever, blocking the queue.
awslocal sqs create-queue --queue-name pdf-processing-dlq

DLQ_ARN=$(awslocal sqs get-queue-attributes \
  --queue-url "$(awslocal sqs get-queue-url --queue-name pdf-processing-dlq --output text --query 'QueueUrl')" \
  --attribute-names QueueArn --output text --query 'Attributes.QueueArn')

# 2. Create the main processing queue with a redrive policy: after 5 failed
#    receive attempts (the worker leaves the message on the queue instead of
#    deleting it), the message moves to the DLQ.
#    Fix: Triple escape inner quotes so they pass cleanly through the AWS CLI parser.
REDRIVE_POLICY="{\\\"deadLetterTargetArn\\\":\\\"${DLQ_ARN}\\\",\\\"maxReceiveCount\\\":\\\"5\\\"}"

awslocal sqs create-queue --queue-name pdf-processing-queue \
  --attributes "{\"RedrivePolicy\":\"${REDRIVE_POLICY}\",\"VisibilityTimeout\":\"900\"}"

# 3. Create the S3 bucket
awslocal s3 mb s3://my-pdf-bucket

# 4. Bind S3 Events to SQS Notifications. ObjectRemoved is included so the
#    worker can clean up vectors/tables when a source PDF is deleted.
NOTIFICATION_JSON='{
  "QueueConfigurations": [
    {
      "QueueArn": "arn:aws:sqs:us-east-1:000000000000:pdf-processing-queue",
      "Events": ["s3:ObjectCreated:*", "s3:ObjectRemoved:*"],
      "Filter": {
        "Key": {
          "FilterRules": [
            { "Name": "suffix", "Value": ".pdf" }
          ]
        }
      }
    }
  ]
}'

awslocal s3api put-bucket-notification-configuration \
  --bucket my-pdf-bucket \
  --notification-configuration "$NOTIFICATION_JSON"

echo "----------- Infrastructure Ready: main queue, DLQ, and S3 notifications -----------"
